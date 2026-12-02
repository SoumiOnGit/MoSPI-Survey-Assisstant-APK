"""Versioned local JSON registry with strict source verification.

The pilot deliberately avoids new infrastructure: the registry is a directory
of small JSON files plus a deterministic content hash.  Every rule is checked
against the *loaded index* before it may be used:

* the chunk exists in the current corpus;
* the recorded body hash matches the chunk body;
* the character offsets are inside the body and, when supplied, the source
  text equals the exact slice;
* declared document/version/section/page metadata matches the index record;
* the chunk belongs to the same survey as the rule (FR-05 isolation).

A rule that fails any check is excluded from the registry.  With
``strict=True`` the load raises instead, which is what tests and authoring
tools use; the runtime uses ``strict=False`` so one bad rule cannot take an
entire request path down.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .model import Rule
from .schema import RuleSchemaError, parse_rule


class RuleRegistryError(ValueError):
    def __init__(self, issues: Iterable[str]):
        self.issues = tuple(issues)
        super().__init__("; ".join(self.issues))


@dataclass(frozen=True)
class RegistryIssue:
    source: str
    rule_id: str | None
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "rule_id": self.rule_id,
                "message": self.message}


@dataclass(frozen=True)
class RuleRegistry:
    rules: tuple[Rule, ...]
    version: str
    issues: tuple[RegistryIssue, ...] = ()
    source_paths: tuple[str, ...] = ()

    @property
    def approved_rules(self) -> tuple[Rule, ...]:
        return tuple(r for r in self.rules if r.approved)

    @property
    def candidate_rules(self) -> tuple[Rule, ...]:
        return tuple(r for r in self.rules if r.verification.status == "candidate")

    def for_survey(self, survey_id: str | None,
                   *, approved_only: bool = True) -> tuple[Rule, ...]:
        if not survey_id:
            return ()
        return tuple(
            r for r in self.rules
            if r.survey_id == survey_id
            and (not approved_only or r.approved))

    def by_id(self, rule_id: str) -> Rule | None:
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "rule_count": len(self.rules),
            "approved_count": len(self.approved_rules),
            "candidate_count": len(self.candidate_rules),
            "issues": [i.as_dict() for i in self.issues],
            "source_paths": list(self.source_paths),
        }


def _as_lookup(chunk_lookup: Mapping[str, dict] | Callable[[str], dict | None]
               ) -> Callable[[str], dict | None]:
    if callable(chunk_lookup):
        return chunk_lookup
    return lambda chunk_id: chunk_lookup.get(chunk_id)


def _resolve_body(chunk: Any) -> str | None:
    if chunk is None:
        return None
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, Mapping):
        body = chunk.get("body")
        if body is not None:
            return str(body)
        text = chunk.get("text")
        if text is not None:
            return str(text)
    return None


def _check_metadata(rule: Rule, chunk: Mapping[str, Any],
                    span, where: str) -> list[str]:
    problems: list[str] = []
    expected = {
        "document_id": (span.document_id, chunk.get("document_id")),
        "document_version": (span.document_version, chunk.get("version")),
        "chapter": (span.chapter, chunk.get("chapter")),
        "section": (span.section, chunk.get("section")),
        "printed_page": (span.printed_page, chunk.get("printed_page")),
        "pdf_page": (span.pdf_page, chunk.get("pdf_page")),
    }
    for name, (declared, actual) in expected.items():
        if declared is None:
            continue
        if actual is None or str(declared) != str(actual):
            problems.append(
                f"{where}: {name} {declared!r} does not match index "
                f"({actual!r})")
    if str(chunk.get("survey_id")) != rule.survey_id:
        problems.append(
            f"{where}: chunk survey {chunk.get('survey_id')!r} is not the "
            f"rule survey {rule.survey_id!r}")
    return problems


def verify_rule_sources(rule: Rule, chunk_lookup) -> list[str]:
    """Return a list of provenance problems (empty = verified)."""
    lookup = _as_lookup(chunk_lookup)
    problems: list[str] = []
    for span in rule.source_spans:
        where = f"{rule.rule_id}/{span.span_id}"
        chunk = lookup(span.chunk_id)
        body = _resolve_body(chunk)
        if body is None:
            problems.append(f"{where}: chunk {span.chunk_id!r} not in index")
            continue
        actual_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if actual_sha != span.body_sha256:
            problems.append(
                f"{where}: body hash changed "
                f"({span.body_sha256[:12]}… != {actual_sha[:12]}…)")
            continue
        if span.char_end > len(body):
            problems.append(
                f"{where}: char_end {span.char_end} exceeds body length "
                f"{len(body)}")
            continue
        if span.char_start >= span.char_end:
            problems.append(f"{where}: empty character span")
            continue
        if span.source_text is not None:
            actual = body[span.char_start:span.char_end]
            if actual != span.source_text:
                problems.append(
                    f"{where}: source_text does not match the declared offsets")
                continue
        problems.extend(_check_metadata(rule, chunk, span, where))
    return problems


def _canonical_hash(records: Iterable[dict[str, Any]]) -> str:
    material = "\n".join(
        json.dumps(record, sort_keys=True, ensure_ascii=False,
                   separators=(",", ":"))
        for record in sorted(records, key=lambda r: str(r.get("rule_id"))))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _iter_rule_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.iterdir()
                      if p.is_file() and p.suffix.lower() == ".json")
    raise RuleRegistryError([f"registry path not found: {path}"])


def load_registry(path: str | Path,
                  chunk_lookup: Mapping[str, dict] | Callable[[str], dict | None],
                  *, strict: bool = False,
                  verify_sources: bool = True) -> RuleRegistry:
    """Load every ``*.json`` rule file under ``path`` and verify provenance."""
    root = Path(path)
    issues: list[RegistryIssue] = []
    accepted: list[Rule] = []
    records: list[dict[str, Any]] = []
    used_paths: list[str] = []
    seen_ids: set[str] = set()

    try:
        files = _iter_rule_files(root)
    except RuleRegistryError as exc:
        if strict:
            raise
        issues.extend(RegistryIssue(str(root), None, m) for m in exc.issues)
        return RuleRegistry((), "empty", tuple(issues), ())

    for file_path in files:
        used_paths.append(str(file_path))
        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append(RegistryIssue(str(file_path), None,
                                        f"cannot read JSON: {exc}"))
            continue
        documents = raw if isinstance(raw, list) else [raw]
        for document in documents:
            rule_id = (document.get("rule_id")
                       if isinstance(document, Mapping) else None)
            try:
                rule = parse_rule(document, source_path=str(file_path))
            except RuleSchemaError as exc:
                issues.append(RegistryIssue(str(file_path), rule_id, str(exc)))
                continue
            if rule.rule_id in seen_ids:
                issues.append(RegistryIssue(
                    str(file_path), rule.rule_id,
                    "duplicate rule_id; the later definition is ignored"))
                continue
            if verify_sources:
                problems = verify_rule_sources(rule, chunk_lookup)
                if problems:
                    issues.extend(RegistryIssue(str(file_path), rule.rule_id, p)
                                  for p in problems)
                    continue
            seen_ids.add(rule.rule_id)
            accepted.append(rule)
            records.append(document)

    registry = RuleRegistry(
        rules=tuple(accepted),
        version=_canonical_hash(records) if records else "empty",
        issues=tuple(issues),
        source_paths=tuple(used_paths),
    )
    if strict and issues:
        raise RuleRegistryError(i.message for i in issues)
    return registry


def combine_registries(registries: Iterable[RuleRegistry],
                       *, strict: bool = False) -> RuleRegistry:
    """Combine already-verified registries, rejecting duplicate ids."""
    rules: list[Rule] = []
    issues: list[RegistryIssue] = []
    seen: set[str] = set()
    versions: list[str] = []
    paths: list[str] = []
    for registry in registries:
        versions.append(registry.version)
        paths.extend(registry.source_paths)
        issues.extend(registry.issues)
        for rule in registry.rules:
            if rule.rule_id in seen:
                issues.append(RegistryIssue(
                    rule.source_path or "<combined>", rule.rule_id,
                    "duplicate rule_id across registries"))
                continue
            seen.add(rule.rule_id)
            rules.append(rule)
    if strict and issues:
        raise RuleRegistryError(i.message for i in issues)
    version = hashlib.sha256("|".join(sorted(versions)).encode("utf-8")).hexdigest()
    return RuleRegistry(tuple(rules), version, tuple(issues), tuple(paths))
