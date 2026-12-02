"""RAG pipeline: retrieve -> judge evidence -> generate -> ground -> respond.

Implements the `POST /api/v1/ask` semantics from docs/api.md:

  answered                evidence above floor, answer grounded and cited
  insufficient_evidence   documentation does not support an answer — either
                          deterministically (best passage below the relevance
                          floor with no keyword match: no LLM call at all) or
                          by the model's CANNOT_ESTABLISH signal (FR-08)
  conflicting_evidence    passages/versions disagree — flagged, never
                          silently resolved (FR-09)

Every decision is deterministic and unit-testable; the LLM only drafts text.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from .. import config
from ..language import (Translator, TranslationUnavailable, build_translator,
                        detect_language, is_hindi, to_devanagari)
from ..retrieval.abbreviations import (definition_quote, definition_target,
                                       is_acronym_term)
from ..retrieval.evidence import StructuredEvidence, structured_from_result
from ..retrieval.hybrid import Retriever
from ..retrieval.index import index_version as compute_index_version
from .providers import (GenerationUnavailable, LLMClient, ProviderError,
                        build_llm_client, redact_secrets)
from .prompts import (PROMPT_VERSION, ascii_math, build_messages, is_verbatim_from,
                      parse_answer, strip_unverifiable_markers)
from .validation import validate_answer

PAGE_LABEL = "printed p.{0}"

# Acronyms in parentheses, e.g. "Consumer Price Index (CPI) - ...".
_ACRONYM = re.compile(r"\(([A-Z][A-Z0-9&]{1,9})\)")


@lru_cache(maxsize=4)
def load_survey_scopes(raw_dir: str) -> dict[str, dict]:
    """survey_id -> {"name", "aliases"} from the knowledge-source manifests.

    Aliases are the acronym declared in the survey name (``CPI``) plus the
    survey_id prefix — enough to catch "the CPI rent schedule" when the NHIS
    manual is selected, without a hardcoded survey registry.

    A manifest may declare ``aliases:`` explicitly. Reference works such as the
    NIC and NCO code lists would otherwise claim the bare acronym ("NIC"),
    which would refuse every PLFS/NSS question that mentions an industry code.
    """
    scopes: dict[str, dict] = {}
    for manifest in sorted(Path(raw_dir).glob("*/manifest.yaml")):
        data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        survey_id = data.get("survey_id", manifest.parent.name)
        name = data.get("survey_name", survey_id)
        declared = data.get("aliases")
        if declared is None:
            aliases = ({survey_id.split("_")[0].upper()}
                       | set(_ACRONYM.findall(name)))
        else:
            aliases = {str(a).strip().upper() for a in declared
                       if str(a).strip()}
        scopes[survey_id] = {"name": name, "aliases": sorted(aliases)}
    return scopes


def foreign_survey_mention(question: str, survey_id: str | None,
                           scopes: dict[str, dict]) -> dict | None:
    """Return the other survey explicitly named in the question, if any.

    Survey isolation (FR-05) plus abstention-over-guessing (FR-08): when an
    investigator asks a CPI question with the NHIS manual selected, the
    manuals cannot answer it — and answering from the wrong survey corrupts
    field entries. Behaviour is deterministic and needs no LLM call.
    """
    if not survey_id or not scopes:
        return None
    own = set(scopes.get(survey_id, {}).get("aliases", []))
    for other_id, info in scopes.items():
        if other_id == survey_id:
            continue
        for alias in info["aliases"]:
            if alias in own:
                continue
            if re.search(rf"\b{re.escape(alias)}\b", question, flags=re.I):
                return {"survey_id": other_id, "name": info["name"],
                        "alias": alias}
    return None


@dataclass
class Evidence:
    citation_id: int
    chunk: dict
    score: float
    structured: StructuredEvidence | None = None

    @property
    def provenance(self) -> str:
        c = self.chunk
        page = (PAGE_LABEL.format(c["printed_page"]) if c["printed_page"] is not None
                else f"PDF p.{c['pdf_page']}")
        origin = " > ".join(x for x in (c["chapter"], c["section"]) if x) or "(front matter)"
        return f"{c['survey_id']} | {origin} | {page}"

    @property
    def passage(self) -> str:
        """The chunk body exactly as indexed, without a synthetic header.

        The indexed ``body`` starts at the section text; ``text`` (not used
        here) is the body prefixed with a provenance header.  Never drop the
        first paragraph: a body may legitimately contain blank lines, and the
        earlier ``partition("\\n\\n")`` returned only the remainder.
        """
        return self.chunk["body"].strip()

    def as_citation(self, snippet_chars: int = 500) -> dict:
        c = self.chunk
        passage = " ".join(self.passage.split())
        return {
            "citation_id": self.citation_id,
            "document_title": c["document_title"],
            "document_version": c["version"],
            "section": " > ".join(x for x in (c["chapter"], c["section"]) if x),
            "page": c["printed_page"] if c["printed_page"] is not None else c["pdf_page"],
            "snippet": passage[:snippet_chars],
            "retrieval_score": round(self.score, 4),
            "chunk_id": c["chunk_id"],
        }


def evidence_from_results(results) -> list[Evidence]:
    return [Evidence(citation_id=i, chunk=r.chunk, score=r.score,
                     structured=structured_from_result(r))
            for i, r in enumerate(results, start=1)]


# Words that carry no topic. A BM25 hit on one of these alone says nothing
# about relevance: "what is the ..." matches almost any passage.
_TOPIC_STOPWORDS = frozenset("""
a about after all also an and any are as at be been before but by can could
did do does for from had has have how i if in into is it its me might more my
no not of on or our shall should so than that the their them then there these
they this those to was we were what when where which who why will with would
you your
""".split())
_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def shares_topic_word(question: str, chunk: dict) -> bool:
    """True when the question and the passage share a word that names a topic.

    The keyword escape from the relevance floor exists for exact item codes and
    rare terms ("6.14 house rent"), not for a match on "what", "is" or "the".
    Without this check an off-topic question can ride a stopword hit past the
    floor and the model then answers it from outside knowledge (FR-08).
    """
    words = {w for w in _WORD_RE.findall(question.lower())
             if len(w) > 2 and w not in _TOPIC_STOPWORDS}
    if not words:
        return False
    text = " ".join(str(chunk.get(k) or "")
                    for k in ("body", "chapter", "section"))
    return bool(words & set(_WORD_RE.findall(text.lower())))


def has_version_spread(evidence: list[Evidence]) -> bool:
    """Top evidence spans different document versions of the same survey —
    the one deterministic signal that passages might disagree (FR-09)."""
    versions = {(e.chunk["survey_id"], e.chunk["version"]) for e in evidence}
    surveys = {s for s, _ in versions}
    return len(versions) > 1 and len(surveys) == 1


class RagPipeline:
    def __init__(self, retriever: Retriever, client: LLMClient,
                 relevance_floor: float = config.RELEVANCE_FLOOR,
                 survey_scopes: dict[str, dict] | None = None,
                 translator: Translator | None = None,
                 use_plan: bool | None = None,
                 rule_engine=None):
        self.retriever = retriever
        self.client = client
        self.relevance_floor = relevance_floor
        self.survey_scopes = survey_scopes
        # Stage 2 planning is additive; the evaluation runner can force the
        # baseline path without changing the public API.
        self.use_plan = (config.RETRIEVAL_PLAN_ENABLED
                         if use_plan is None else bool(use_plan))
        # Loaded lazily on the first Hindi question: the English path never
        # pays for it (8 GB RAM budget).
        self.translator = translator
        # Stage 3 is opt-in.  When the flag is off this stays None and no rule
        # registry is read, so disabled requests are unchanged.
        self.rule_engine = rule_engine
        self.rule_engine_error: str | None = None
        if self.rule_engine is None and config.RULE_ENGINE_ENABLED:
            self.rule_engine = self._build_rule_engine()

    def _build_rule_engine(self):
        try:
            from ..rules import RuleEngine, load_registry
            registry = load_registry(
                config.RULE_REGISTRY_DIR,
                self.retriever.chunk_by_id,
                strict=config.RULE_REGISTRY_STRICT)
            return RuleEngine(
                registry, self.retriever.chunk_by_id,
                approved_only=config.RULE_ENGINE_APPROVED_ONLY)
        except Exception as exc:   # a bad registry must not break the API
            self.rule_engine_error = f"{type(exc).__name__}: {exc}"[:300]
            return None

    @property
    def rule_registry_version(self) -> str | None:
        return self.rule_engine.version if self.rule_engine is not None else None

    def _scopes(self) -> dict[str, dict]:
        if self.survey_scopes is None:
            self.survey_scopes = load_survey_scopes(
                str(config.PROCESSED_DIR.parent / "raw"))
        return self.survey_scopes

    @classmethod
    def from_index(cls, client: LLMClient | None = None, **kwargs) -> "RagPipeline":
        retriever = Retriever.load(config.INDEX_DIR)
        client = client or build_llm_client()
        # Groq translation reuses the answer client; the local bridge keeps its
        # own lazily-loaded model.
        kwargs.setdefault("translator", build_translator(client))
        return cls(retriever, client, **kwargs)

    # ------------------------------------------------------------------ ask

    def _definition_check(self, question: str, survey_id: str | None):
        """Handle a "what is X?" question deterministically.

        The corpus is the authority on what a term means. If the selected
        manual does not define the term, the answer is a refusal - never the
        model's guess - and the refusal names the manual that does define it,
        so the field official can switch the survey picker.

        Returns (status, answer, citations, warnings) or None when the normal
        path should continue.
        """
        term = definition_target(question)
        if not term:
            return None

        abbr = self.retriever.abbreviations.get(term, survey_id)
        if abbr is not None:
            # The selected manual defines the term; the query expansion makes
            # the defining passage reachable, so the model may answer.
            return None

        other = self.retriever.abbreviations.get(term)
        if other is not None and other.survey_id != survey_id:
            name = self._scopes().get(other.survey_id, {}).get("name", other.survey_id)
            limitation = (
                f"'{term}' is not defined in the manual of the selected "
                f"survey. It is defined in {name} - switch the survey in the "
                "picker and ask again, or consult your supervisor.")
            warning = "term_defined_in_other_survey"
        else:
            limitation = (
                f"The indexed manual does not define '{term}'. The assistant "
                "will not guess what a term means - consult the manual itself "
                "or your supervisor.")
            warning = "term_not_defined"

        return (
            "insufficient_evidence",
            {"situation": "", "instruction": "", "application": "",
             "source_summary": "", "limitation": limitation},
            [],
            [warning],
        )

    def _definition_answer(self, question: str, survey_id: str | None,
                           term: str, abbr) -> dict | None:
        """Answer "what is X?" from the manual's own definition.

        The corpus states the definition once, in words. A 3B model asked to
        expand an acronym tends to invent one ("FSU stands for Sample Unit" -
        the manual says First Stage Unit), so the definition is quoted from
        the passage that contains it and the model is not consulted at all.
        """
        chunk = self.retriever.chunk_by_id(abbr.chunk_ids[0])
        if chunk is None:
            return None
        quote = definition_quote(chunk["body"], abbr.expansion, term)
        if not quote:
            return None

        manual = chunk.get("document_title", "the manual")
        version = chunk.get("version", "")
        origin = " > ".join(x for x in (chunk.get("chapter"), chunk.get("section")) if x)
        page = (PAGE_LABEL.format(chunk["printed_page"])
                if chunk.get("printed_page") is not None
                else f"PDF p.{chunk.get('pdf_page')}")
        score = 0.0
        try:
            result = self.retriever.chunk_result(chunk["chunk_id"], query=question)
            score = result.score if result else 0.0
        except Exception:            # pragma: no cover - scoring is cosmetic
            score = 0.0

        # The direct answer comes first (it is displayed as "Answer"); the
        # manual's definition is quoted below it, so nothing is restated.
        answer = {
            "situation": (f"In this manual, {term} stands for "
                          f"{abbr.expansion} [1]."),
            "instruction": f'"{quote}" [1]',
            "application": "",
            "source_summary": f"{manual}, {origin or 'the manual'}, {page} [1]",
            "limitation": (f"This is the meaning used in {manual} "
                           f"(version {version}). If your assignment uses a "
                           "different definition, confirm with your survey "
                           "supervisor."),
        }
        citation = {
            "citation_id": 1,
            "document_title": manual,
            "document_version": version,
            "section": origin,
            "page": chunk["printed_page"] if chunk.get("printed_page") is not None
                    else chunk.get("pdf_page"),
            "snippet": quote[:500],
            "retrieval_score": round(score, 4),
            "chunk_id": chunk["chunk_id"],
        }
        return self._respond(
            "answered", answer, [citation], [],
            retrieval_ms=0, generation_ms=0, survey_id=survey_id,
            t_all=time.perf_counter(), question=question)

    def ask(self, question: str, survey_id: str | None = None,
            top_k: int = config.DEFAULT_TOP_K, language: str = "auto") -> dict:
        """Answer a question, bridging Hindi input and rendering Hindi output.

        ``language`` is ``auto`` (default), ``en`` or ``hi``. In ``auto`` the
        script of the question decides both: Devanagari or romanised Hindi is
        translated to English for retrieval, and the grounded English answer is
        then rendered in Hindi.

        The manual's own wording is never replaced by a translation in the
        citation path — the English passage stays authoritative and a Hindi
        rendering is added as a separate, labelled field (``instruction_hi``).
        """
        t_ask = time.perf_counter()
        requested = (language or "auto").strip().lower()
        if requested not in ("auto", "en", "hi"):
            requested = "auto"
        t_detect = time.perf_counter()
        detected = detect_language(question)
        language_detection_ms = round(
            (time.perf_counter() - t_detect) * 1000, 1)
        answer_language = "hi" if (
            requested == "hi" or (requested == "auto" and is_hindi(detected))
        ) else "en"

        warnings: list[str] = []
        working = question
        bridge_ms = 0
        localise_ms = 0
        if is_hindi(detected):
            bridge_started = time.perf_counter()
            bridged, bridge_warnings = self._bridge_question(question, detected)
            bridge_ms = int((time.perf_counter() - bridge_started) * 1000)
            warnings.extend(bridge_warnings)
            if bridged is None:
                response = self._translation_unavailable_response(
                    question, survey_id, warnings)
                # The reply is in English because the bridge is missing; say so
                # rather than labelling it Hindi.
                response.setdefault("provenance", {}).update(
                    {"question_language": detected, "answer_language": "en"})
                timings = response["provenance"].setdefault("timings_ms", {})
                timings.update({
                    "language_detection_ms": language_detection_ms,
                    "translation_bridge_ms": bridge_ms,
                    "localise_ms": 0,
                    "pipeline_total_ms": round(
                        (time.perf_counter() - t_ask) * 1000, 1),
                })
                return response
            working = bridged

        response = self._ask_core(working, survey_id=survey_id, top_k=top_k)

        provenance = response.setdefault("provenance", {})
        provenance["question_language"] = detected
        provenance["answer_language"] = answer_language
        timings = provenance.setdefault("timings_ms", {})
        timings["language_detection_ms"] = language_detection_ms
        timings["translation_bridge_ms"] = bridge_ms

        if answer_language == "hi" and response.get("status") == "evidence_only":
            # Generation is down; translating the fallback notice would add a
            # slow NLLB call to an already degraded request. The manual
            # passages are English anyway, so keep the notice in English and
            # label the answer accordingly.
            answer_language = "en"
            provenance["answer_language"] = "en"
        if answer_language == "hi":
            localise_started = time.perf_counter()
            response, localise_warnings = self._localise(response)
            localise_ms = int((time.perf_counter() - localise_started) * 1000)
            timings["localise_ms"] = localise_ms
            warnings.extend(localise_warnings)
            if "translation_unavailable" in localise_warnings:
                # Nothing was rendered in Hindi; do not claim it was.
                answer_language = "en"
                provenance["answer_language"] = "en"
        if answer_language == "hi":
            # _ask_core measures retrieval+generation only; translation happens
            # here and is often the largest Hindi stage.
            latency = provenance.setdefault("latency_ms", {})
            latency["translation"] = bridge_ms + localise_ms
        if warnings:
            response["warnings"] = sorted(set(response.get("warnings", []) + warnings))
        timings["pipeline_total_ms"] = round(
            (time.perf_counter() - t_ask) * 1000, 1)
        return response

    # ------------------------------------------------------------------ Hindi

    def english_question(self, question: str) -> tuple[str | None, str, list[str]]:
        """(question for the English index, detected language, warnings).

        Used by the Hindi evaluation to measure the bridge on its own, without
        spending an LLM call. ``None`` means the bridge is not installed.
        """
        detected = detect_language(question)
        if not is_hindi(detected):
            return question, detected, []
        bridged, warnings = self._bridge_question(question, detected)
        return bridged, detected, warnings

    def _bridge_question(self, question: str, language: str):
        """Translate a Hindi question to English for the English index.

        Romanised input is transliterated to Devanagari first: the translation
        model expects the script, and field officers type "kiraya kaise darj
        karein". Returns (english_question, warnings) or (None, warnings) when
        the bridge is not installed.
        """
        translator = self.translator
        if translator is None or not getattr(translator, "enabled", False):
            return None, ["translation_unavailable"]
        source = to_devanagari(question) if language == "hi-Latn" else question
        try:
            result = translator.to_english(source)
        except TranslationUnavailable:
            return None, ["translation_unavailable"]
        english = (result.text or "").strip()
        if not english:
            return None, ["translation_unavailable"]
        warnings: list[str] = []
        if "translation_acronym_changed" in result.warnings:
            warnings.append("question_acronym_changed")
        return english, warnings

    def _localise(self, response: dict):
        """Render the assistant's prose in Hindi; keep the quotation verbatim."""
        translator = self.translator
        answer = response.get("answer") or {}
        if translator is None or not getattr(translator, "enabled", False):
            return response, ["translation_unavailable"]

        # ``instruction`` is the manual's own sentence (a verified quotation);
        # only the assistant's own prose is rendered in Hindi.
        prose = [k for k in ("situation", "application", "limitation")
                 if (answer.get(k) or "").strip()]

        translated: dict[str, str] = {}
        instruction_hi: str | None = None
        warnings: list[str] = []
        try:
            quote = (answer.get("instruction") or "").strip()
            translate_quote = bool(quote) and "instruction" not in prose
            batch = [answer[key] for key in prose] + ([quote] if translate_quote else [])
            # One model call for every field: the bridge is the slow part, and
            # the fields are independent sentences.
            if hasattr(translator, "to_hindi_many"):
                results = translator.to_hindi_many(batch)
            else:
                results = [translator.to_hindi(text) for text in batch]
            for key, result in zip(prose, results):
                translated[key] = result.text
                warnings.extend(result.warnings)
            if translate_quote:
                result = results[len(prose)]
                instruction_hi = result.text
                warnings.extend(result.warnings)
        except TranslationUnavailable:
            return response, ["translation_unavailable"]

        for key, text in translated.items():
            if text.strip():
                answer[key] = text
        if instruction_hi:
            answer["instruction_hi"] = instruction_hi
        response["answer"] = answer
        response["provenance"]["translation"] = "machine"
        return response, sorted(set(warnings))

    def _translation_unavailable_response(self, question: str,
                                          survey_id: str | None,
                                          warnings: list[str]) -> dict:
        return self._respond(
            "insufficient_evidence",
            {"situation": "", "instruction": "", "application": "",
             "source_summary": "",
             "limitation": (
                 "Hindi support is not available on this installation: the "
                 "Hindi-English translation model is missing, so this question "
                 "could not be read. Ask in English, or ask your supervisor to "
                 "install the translation models (docs/hindi.md).")},
            [], sorted(set(warnings + ["translation_unavailable"])),
            retrieval_ms=0, generation_ms=0, survey_id=survey_id,
            t_all=time.perf_counter(), question=question)

    def _evidence_only_response(self, evidence: list[Evidence], *,
                                retrieval_ms: int, generation_ms: int,
                                survey_id: str | None, t_all: float,
                                question: str, timings: dict,
                                reason: str) -> dict:
        """Degraded response: show the retrieved manual passages, no prose.

        This is what the demo serves when every free provider is exhausted,
        rate-limited or unreachable. It is not an answer and it is not cached;
        the status tells the app to render a notice plus the sources.
        """
        citations = [e.as_citation() for e in evidence]
        source_summary = ""
        if citations:
            first = citations[0]
            location = f"{first['document_title']}, {first['section']}"
            if first.get("page") is not None:
                location += f", printed p. {first['page']}"
            source_summary = f"[{first['citation_id']}] {location}"
        answer = {
            "situation": "",
            "instruction": "",
            "application": "",
            "source_summary": source_summary,
            "limitation": (
                "The answer-writing service is temporarily unavailable, so the "
                "assistant cannot compose an answer. The retrieved manual "
                "passages are shown below; read them directly, or ask again "
                "shortly. If this persists, consult your supervisor."),
        }
        response = self._respond(
            "evidence_only", answer, citations,
            ["generation_unavailable"],
            retrieval_ms=retrieval_ms, generation_ms=generation_ms,
            survey_id=survey_id, t_all=t_all, question=question,
            timings=timings)
        # Operator-facing detail, not shown as the answer. Provider errors
        # contain names/status codes, never keys or request headers.
        response["provenance"]["llm_error"] = redact_secrets(reason)[:300]
        return response

    # -------------------------------------------------------------- core flow

    def _ask_core(self, question: str, survey_id: str | None = None,
                  top_k: int = config.DEFAULT_TOP_K) -> dict:
        t_all = time.perf_counter()
        timings: dict = {
            "llm_calls": [],
            "query_rewrite": {
                "method": "deterministic_abbreviation_expansion",
                "llm_calls": 0,
            },
            "reranking": {"present": False, "ms": 0.0},
        }

        # Deterministic scope guard before any retrieval or LLM work: a
        # question that explicitly names another indexed survey cannot be
        # answered from the selected manual (FR-05 survey isolation, FR-08).
        t_scope = time.perf_counter()
        scope = foreign_survey_mention(question, survey_id, self._scopes())
        timings["scope_guard_ms"] = round((time.perf_counter() - t_scope) * 1000, 1)
        if scope is not None:
            return self._respond(
                "insufficient_evidence",
                {"situation": "", "instruction": "", "application": "",
                 "source_summary": "",
                 "limitation": (
                     f"This question refers to {scope['name']}, which is a "
                     "different survey from the selected one. The assistant "
                     "answers only within the selected survey. Select "
                     f"{scope['name']} in the survey picker and ask again — "
                     "or consult your supervisor if that survey is not "
                     "available.")},
                [], ["foreign_survey_mentioned"], 0, 0, survey_id, t_all,
                question, timings=timings)

        # A question that asks what a term means is answered from the manual's
        # own definition, not from the model's memory: a 3B model asked to
        # expand an acronym invents one ("FSU stands for Sample Unit" - the
        # manual says First Stage Unit). No retrieval, no LLM call (FR-08:
        # abstain beats guessing; the corpus is the authority).
        t_definition = time.perf_counter()
        term = definition_target(question)
        timings["definition_lookup_ms"] = round(
            (time.perf_counter() - t_definition) * 1000, 1)
        if term:
            abbr = self.retriever.abbreviations.get(term, survey_id)
            if abbr is not None:
                answered = self._definition_answer(question, survey_id, term, abbr)
                if answered is not None:
                    self._attach_timings(answered, timings)
                    return answered
            else:
                # The term is not defined in the selected manual. If some
                # other indexed manual defines it, say so - the field
                # official only has to switch the survey. If it is an
                # acronym no manual defines, refuse rather than let the
                # model invent an expansion.
                known_elsewhere = self.retriever.abbreviations.get(term)
                if known_elsewhere is not None or is_acronym_term(term):
                    definition = self._definition_check(question, survey_id)
                    if definition is not None:
                        status, answer, citations, warnings = definition
                        return self._respond(
                            status, answer, citations, warnings,
                            retrieval_ms=0, generation_ms=0,
                            survey_id=survey_id, t_all=t_all, question=question,
                            timings=timings)

        t0 = time.perf_counter()
        plan = None
        direct_results = None
        if self.use_plan and hasattr(self.retriever, "search_plan"):
            plan = self.retriever.search_plan(
                question, survey_id=survey_id, top_k=top_k,
                candidate_k=config.CANDIDATE_K,
                semantic_weight=config.SEMANTIC_WEIGHT,
                evidence_budget=config.PLAN_EVIDENCE_BUDGET,
                max_subquestions=config.PLAN_MAX_SUBQUESTIONS,
                max_queries=config.PLAN_MAX_QUERIES,
                variant_weight=config.PLAN_VARIANT_WEIGHT,
                neighbor_limit=config.PLAN_NEIGHBOR_LIMIT,
                neighbor_anchors=config.PLAN_NEIGHBOR_ANCHORS,
                neighbor_factor=config.PLAN_NEIGHBOR_FACTOR,
                max_tokens=config.PLAN_MAX_TOKENS,
            )
            results = plan.results
            direct_results = plan.floor_results
            retrieval_timings = plan.timings
        elif hasattr(self.retriever, "search_with_timings"):
            results, retrieval_timings = self.retriever.search_with_timings(
                question, survey_id=survey_id, top_k=top_k,
                candidate_k=config.CANDIDATE_K,
                semantic_weight=config.SEMANTIC_WEIGHT,
            )
            direct_results = results
        else:  # test doubles only implement search()
            results = self.retriever.search(
                question, survey_id=survey_id, top_k=top_k,
                candidate_k=config.CANDIDATE_K,
                semantic_weight=config.SEMANTIC_WEIGHT,
            )
            direct_results = results
            retrieval_timings = {}
        retrieval_ms = int((time.perf_counter() - t0) * 1000)
        timings["retrieval"] = retrieval_timings
        timings["retrieval_total_ms"] = retrieval_ms
        timings["query_rewrite"]["variants"] = retrieval_timings.get("variants", 1)

        # Deterministic abstention: nothing remotely relevant was retrieved —
        # do not spend an LLM call (FR-08: abstain beats guessing).
        # For the plan path only original/subquestion scores may satisfy the
        # floor; low-weight variants and discounted neighbours cannot.
        if plan is not None:
            best_cosine = self._best_cosine(
                direct_results, attr="primary_semantic_score")
            has_keyword_hit = any(
                getattr(r, "primary_keyword_rank", None) is not None
                and shares_topic_word(question, r.chunk)
                for r in direct_results)
            timings["retrieval_plan"] = {
                "enabled": True,
                "subquestions": len(plan.analysis.subquestions),
                "variants": len(plan.analysis.variants),
                "queries": len(plan.queries),
                "direct": len(plan.direct_results),
                "neighbors": sum(1 for r in plan.results if r.expansion),
                "evidence_budget": plan.evidence_budget,
                "duplicate_rate": plan.timings.get("duplicate_rate", 0.0),
            }
        else:
            best_cosine = self._best_cosine(direct_results)
            has_keyword_hit = any(
                r.keyword_rank is not None and shares_topic_word(question, r.chunk)
                for r in direct_results)
            timings["retrieval_plan"] = {"enabled": False}
        if not direct_results or (best_cosine < self.relevance_floor and not has_keyword_hit):
            return self._respond(
                "insufficient_evidence",
                answer={
                    "situation": "", "instruction": "", "application": "",
                    "source_summary": "",
                    "limitation": ("The available documentation does not establish "
                                   "guidance for this situation. Please consult your "
                                   "supervisor or the authorised source."),
                },
                citations=[], warnings=["no_passage_above_floor"],
                retrieval_ms=retrieval_ms, generation_ms=0, survey_id=survey_id,
                t_all=t_all, question=question, timings=timings,
            )

        t_evidence = time.perf_counter()
        evidence = evidence_from_results(results)
        compare_versions = has_version_spread(evidence)
        prompt_evidence = [
            {"citation_id": e.citation_id, "provenance": e.provenance, "body": e.passage}
            for e in evidence
        ]
        timings["evidence_ms"] = round(
            (time.perf_counter() - t_evidence) * 1000, 1)

        # Stage 3 (opt-in): approved structured rules evaluate after retrieval
        # and before any prompt/LLM work.  A decision short-circuits generation;
        # no applicable rule falls through to the unchanged RAG path.
        rule_engine_warnings: list[str] = []
        t_rule = time.perf_counter()
        if self.rule_engine is not None:
            try:
                rule_evaluation = self.rule_engine.evaluate(
                    question, survey_id, evidence)
            except Exception as exc:        # fail closed, never crash a request
                self.rule_engine_error = f"{type(exc).__name__}: {exc}"[:300]
                rule_evaluation = None
                rule_engine_warnings.append("rule_engine_error")
            timings["rule_engine_ms"] = round(
                (time.perf_counter() - t_rule) * 1000, 1)
            if rule_evaluation is not None:
                ruled = self._rule_response(
                    rule_evaluation, evidence, question, survey_id,
                    retrieval_ms=retrieval_ms, t_all=t_all, timings=timings)
                if ruled is not None:
                    return ruled

        t_prompt = time.perf_counter()
        messages = build_messages(question, prompt_evidence,
                                  compare_versions=compare_versions)

        # Temporary prompt-size diagnostics (no content is logged).
        timings["prompt_system_chars"] = len(messages[0]["content"])
        timings["prompt_user_chars"] = len(messages[1]["content"])
        timings["prompt_total_chars"] = sum(
            len(message.get("content", "")) for message in messages
        )
        timings["prompt_system_words"] = len(
            messages[0]["content"].split()
        )
        timings["prompt_user_words"] = len(
            messages[1]["content"].split()
        )

        timings["prompt_build_ms"] = round(
            (time.perf_counter() - t_prompt) * 1000, 1)

        t1 = time.perf_counter()

        t1 = time.perf_counter()
        try:
            if hasattr(self.client, "chat_with_meta"):
                raw, llm_meta = self.client.chat_with_meta(messages)
            else:  # test doubles only implement chat()
                raw, llm_meta = self.client.chat(messages), {}
        except (GenerationUnavailable, ProviderError) as exc:
            generation_ms = int((time.perf_counter() - t1) * 1000)
            timings["llm_call_ms"] = generation_ms
            timings["llm_client_ms"] = generation_ms
            timings["llm_error"] = redact_secrets(str(exc))[:300]
            # Never invent an answer and never queue the user: return the
            # retrieved passages, clearly labelled, with the failure reason in
            # provenance for the operator.
            return self._evidence_only_response(
                evidence, retrieval_ms=retrieval_ms,
                generation_ms=generation_ms, survey_id=survey_id,
                t_all=t_all, question=question, timings=timings, reason=str(exc))
        generation_ms = int((time.perf_counter() - t1) * 1000)
        llm_meta = llm_meta or {}
        timings["llm_call_ms"] = generation_ms
        timings["llm_client_ms"] = generation_ms
        if llm_meta.get("server_total_ms") is not None:
            timings["llm_server_ms"] = llm_meta.get("server_total_ms")
        timings["llm_calls"].append({
            "name": "answer_generation",
            "provider": llm_meta.get("provider", "ollama"),
            "model": llm_meta.get("model", getattr(self.client, "model", None)),
            "prompt_tokens": llm_meta.get("prompt_tokens"),
            "completion_tokens": llm_meta.get("completion_tokens"),
            "total_ms": generation_ms,
            "server_total_ms": llm_meta.get("server_total_ms"),
            "prompt_ms": llm_meta.get("prompt_ms"),
            "eval_ms": llm_meta.get("eval_ms"),
            "load_ms": llm_meta.get("load_ms"),
            "http_status": llm_meta.get("http_status"),
            "retries": llm_meta.get("retries", 0),
            "ttft_ms": llm_meta.get("ttft_ms"),
        })

        t2 = time.perf_counter()
        parsed = parse_answer(raw)
        timings["parse_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        warnings: list[str] = list(rule_engine_warnings)
        if str(llm_meta.get("done_reason", "")).lower() == "length":
            # The token cap cut generation short; the answer may be incomplete.
            warnings.append("answer_truncated")

        if parsed.cannot_establish:
            return self._respond(
                "insufficient_evidence",
                answer={"situation": "", "instruction": "", "application": "",
                        "source_summary": "",
                        "limitation": ("The available documentation does not establish "
                                       f"guidance for this situation: {parsed.cannot_establish} "
                                       "Please consult your supervisor or the authorised source.")},
                citations=[], warnings=["llm_abstained"],
                retrieval_ms=retrieval_ms, generation_ms=generation_ms,
                survey_id=survey_id, t_all=t_all, question=question,
                checks_ms=int((time.perf_counter() - t2) * 1000),
                llm_meta=llm_meta, timings=timings,
            )

        if parsed.conflict:
            t_citations = time.perf_counter()
            citations = [e.as_citation() for e in evidence]
            timings["citation_format_ms"] = round(
                (time.perf_counter() - t_citations) * 1000, 1)
            return self._respond(
                "conflicting_evidence",
                answer={
                    "situation": "",
                    "instruction": "",
                    "application": ("Two retrieved passages give different "
                                    f"guidance: {parsed.conflict}"),
                    "source_summary": "; ".join(f"[{e.citation_id}] {e.provenance}" for e in evidence[:2]),
                    "limitation": ("The discrepancy cannot be resolved from document "
                                   "metadata alone. Escalate for supervisory review."),
                },
                citations=citations,
                warnings=["conflict_flagged"],
                retrieval_ms=retrieval_ms, generation_ms=generation_ms,
                survey_id=survey_id, t_all=t_all, question=question,
                checks_ms=int((time.perf_counter() - t2) * 1000),
                llm_meta=llm_meta, timings=timings,
            )

        # Grounding: strip [n] markers that point at nothing, and render the
        # PDF's math-alphanumerics as ordinary letters so a formula shows on a
        # phone instead of falling back to missing glyphs.
        passages = {e.citation_id: e.passage for e in evidence}

        if parsed.malformed:
            # A hosted model can ignore the four-header format. That reply is
            # not an answer, and its raw text must never become INSTRUCTION
            # (the UI labels that field as the manual's own words).
            outcome = validate_answer(parsed.sections, passages, malformed=True)
            warnings.extend(outcome.warnings)
            return self._respond(
                outcome.status, answer=outcome.sections, citations=[],
                warnings=warnings,
                retrieval_ms=retrieval_ms, generation_ms=generation_ms,
                survey_id=survey_id, t_all=t_all, question=question,
                checks_ms=int((time.perf_counter() - t2) * 1000),
                llm_meta=llm_meta, timings=timings,
                validation=outcome.report,
            )

        sections = {}
        for name, text in parsed.sections.items():
            cleaned, w = strip_unverifiable_markers(text, {e.citation_id for e in evidence})
            warnings.extend(w)
            cleaned = ascii_math(cleaned)
            # "NONE", "None." and "NONE. [2]" all mean "nothing to show":
            # empty the field so neither the UI nor the translation renders it.
            if re.sub(r"\[\d+\]", "", cleaned).strip().strip(".").strip().lower() in ("none", ""):
                cleaned = ""
            sections[name] = cleaned

        # The INSTRUCTION field is shown to the user as the manual's own words.
        # Keep it only when it actually quotes a retrieved passage: a rule the
        # model composed is not a quotation, however plausible it reads.
        instruction = (sections.get("instruction") or "").strip()
        if instruction and instruction.upper() != "NONE":
            if not is_verbatim_from(instruction, [e.passage for e in evidence]):
                sections["instruction"] = ""
                warnings.append("instruction_not_verbatim")

        # Claim-level validation: unsupported core claims abstain, unsupported
        # secondary claims are removed, and only cited passages are returned.
        outcome = validate_answer(sections, passages)
        warnings.extend(outcome.warnings)
        sections = outcome.sections

        t_citations = time.perf_counter()
        if outcome.status != "answered":
            timings["citation_format_ms"] = round(
                (time.perf_counter() - t_citations) * 1000, 1)
            return self._respond(
                outcome.status, answer=sections, citations=[],
                warnings=warnings,
                retrieval_ms=retrieval_ms, generation_ms=generation_ms,
                survey_id=survey_id, t_all=t_all, question=question,
                checks_ms=int((time.perf_counter() - t2) * 1000),
                llm_meta=llm_meta, timings=timings,
                validation=outcome.report,
            )

        used = set(outcome.used_citation_ids)
        by_id = {e.citation_id: e for e in evidence}
        first = by_id[outcome.used_citation_ids[0]].as_citation()
        location = f"{first['document_title']}, {first['section']}"
        if first.get("page") is not None:
            location += f", printed p. {first['page']}"
        # The reference line comes from citation metadata, never from the model:
        # a small model asked for a page number invents one.
        sections["source_summary"] = f"[{first['citation_id']}] {location}"

        if best_cosine < self.relevance_floor + 0.05:
            warnings.append("low_evidence_margin")

        # Only passages the final answer actually cites are returned; their
        # chunk ids, sections and pages are preserved verbatim.
        citations = [e.as_citation() for e in evidence if e.citation_id in used]
        timings["citation_format_ms"] = round(
            (time.perf_counter() - t_citations) * 1000, 1)
        return self._respond(
            "answered", answer=sections,
            citations=citations,
            warnings=warnings,
            retrieval_ms=retrieval_ms, generation_ms=generation_ms,
            survey_id=survey_id, t_all=t_all, question=question,
            checks_ms=int((time.perf_counter() - t2) * 1000),
            llm_meta=llm_meta, timings=timings,
            validation=outcome.report,
        )

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _attach_timings(response: dict, timings: dict) -> None:
        """Attach per-stage timings to an already-built response."""
        if not timings:
            return
        provenance = response.setdefault("provenance", {})
        provenance.setdefault("timings_ms", {}).update(timings)

    @staticmethod
    def _best_cosine(results, attr: str = "semantic_score") -> float:
        """Best raw cosine similarity across fused results (1.0 = identical).

        ``attr`` lets the plan path use ``primary_semantic_score`` so a
        low-weight variant or a neighbour cannot lift the Stage 1 floor.
        """
        scores = [getattr(r, attr, None) for r in results]
        return max((s for s in scores if s is not None), default=0.0)

    def _rule_response(self, evaluation, evidence: list[Evidence],
                       question: str, survey_id: str | None, *,
                       retrieval_ms: int, t_all: float,
                       timings: dict) -> dict | None:
        """Turn a rule evaluation into the existing response contract.

        A conclusive decision is validated by Stage 1 before it is returned.
        Unknown/conflicting decisions abstain with the existing status
        vocabulary; detailed diagnostics stay in ``provenance.rule_evaluation``.
        """
        from ..rules.model import RULE_CONCLUSIVE, RULE_CONFLICT

        if evaluation.status == RULE_CONFLICT:
            by_chunk = {e.chunk["chunk_id"]: e for e in evidence}
            cited = [by_chunk[cid] for cid in evaluation.source_chunk_ids
                     if cid in by_chunk]
            citations = [e.as_citation() for e in cited]
            source_summary = "; ".join(
                f"[{e.citation_id}] {e.provenance}" for e in cited[:2])
            answer = {
                "situation": "",
                "instruction": "",
                "application": (
                    "The indexed manual rules that bear on this question "
                    "disagree, and no explicit precedence is available in the "
                    "source text."),
                "source_summary": source_summary,
                "limitation": (
                    "This is an unresolved source conflict. The assistant "
                    "does not choose the newer or more specific passage. "
                    "Escalate for supervisory review."),
            }
            return self._respond(
                "conflicting_evidence", answer, citations,
                ["rule_engine_conflict"],
                retrieval_ms=retrieval_ms, generation_ms=0,
                survey_id=survey_id, t_all=t_all, question=question,
                timings=timings, rule_evaluation=evaluation)

        if evaluation.status != RULE_CONCLUSIVE:
            missing = ", ".join(evaluation.missing_facts)
            detail = f" Missing facts: {missing}." if missing else ""
            answer = {
                "situation": "", "instruction": "", "application": "",
                "source_summary": "",
                "limitation": (
                    "The indexed manual contains a rule for this topic, but "
                    "the question does not state every fact the rule "
                    f"requires.{detail} No conclusion is drawn from a missing "
                    "or ambiguous fact. Please rephrase the question with the "
                    "explicit details, or consult your supervisor."),
            }
            return self._respond(
                "insufficient_evidence", answer, [],
                ["rule_engine_unknown"],
                retrieval_ms=retrieval_ms, generation_ms=0,
                survey_id=survey_id, t_all=t_all, question=question,
                timings=timings, rule_evaluation=evaluation)

        built = self.rule_engine.answer_sections(
            evaluation, self.rule_engine.registry, evidence)
        if built is None:
            # The source passage was not retrieved: never manufacture a
            # citation; fall through to the existing RAG path.
            return None
        sections, _used = built
        passages = {e.citation_id: e.passage for e in evidence}
        outcome = validate_answer(sections, passages)
        warnings = ["rule_engine_applied", *outcome.warnings]
        if outcome.status != "answered":
            return self._respond(
                "insufficient_evidence", outcome.sections, [],
                ["rule_validation_failed", *outcome.warnings],
                retrieval_ms=retrieval_ms, generation_ms=0,
                survey_id=survey_id, t_all=t_all, question=question,
                timings=timings, validation=outcome.report,
                rule_evaluation=evaluation)

        by_id = {e.citation_id: e for e in evidence}
        used = [i for i in outcome.used_citation_ids if i in by_id]
        if not used:
            return None
        first = by_id[used[0]].as_citation()
        location = f"{first['document_title']}, {first['section']}"
        if first.get("page") is not None:
            location += f", printed p. {first['page']}"
        sections["source_summary"] = f"[{first['citation_id']}] {location}"
        citations = [by_id[i].as_citation() for i in used]
        return self._respond(
            "answered", sections, citations, warnings,
            retrieval_ms=retrieval_ms, generation_ms=0,
            survey_id=survey_id, t_all=t_all, question=question,
            timings=timings, validation=outcome.report,
            rule_evaluation=evaluation)


    def _respond(self, status: str, answer: dict, citations: list, warnings: list,
                 retrieval_ms: int, generation_ms: int, survey_id: str | None,
                 t_all: float, question: str, checks_ms: int = 0,
                 llm_meta: dict | None = None,
                 timings: dict | None = None,
                 validation: dict | None = None,
                 rule_evaluation=None) -> dict:
        t_response = time.perf_counter()
        provenance = {
            "survey_id": survey_id,
            "index_version": self.index_version,
            "llm": self.client.model,
            "embeddings": self.retriever.vindex.model_name,
            "prompt_version": PROMPT_VERSION,
            "latency_ms": {
                "retrieval": retrieval_ms,
                "generation": generation_ms,
                "checks": checks_ms,
                "total": int((time.perf_counter() - t_all) * 1000),
            },
        }
        # Additive measurement only; clients that do not know the field ignore
        # it. Token counts and server-side phase durations come from Ollama.
        if llm_meta:
            provenance["llm_metrics"] = llm_meta
        if validation is not None:
            provenance["validation"] = validation
        if rule_evaluation is not None:
            provenance["rule_evaluation"] = rule_evaluation.as_dict()
            provenance["rule_registry_version"] = rule_evaluation.registry_version
        if self.rule_engine_error:
            provenance["rule_engine_error"] = self.rule_engine_error
        if timings is not None:
            measured = dict(timings)
            measured["response_build_ms"] = round(
                (time.perf_counter() - t_response) * 1000, 1)
            provenance["timings_ms"] = measured
        return {
            "status": status,
            "answer": answer,
            "citations": citations,
            "warnings": warnings,
            "provenance": provenance,
        }

    @property
    def index_version(self) -> str:
        return compute_index_version(self.retriever.vindex)
