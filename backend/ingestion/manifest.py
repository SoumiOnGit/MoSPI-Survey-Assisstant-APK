"""Manifest loading: the authoritative source of survey/document metadata.

See data/raw/<survey_id>/manifest.yaml for the schema. All metadata attached to
chunks (survey, round, version, title, ...) originates here (FR-01, FR-12).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DocumentSpec:
    document_id: str
    file: str
    title: str
    version: str
    effective_date: str = ""
    issuer: str = ""
    language: str = "en"
    notes: str = ""
    path: Path = field(default=Path(), repr=False)  # resolved absolute path


@dataclass(frozen=True)
class SurveyManifest:
    survey_id: str
    survey_name: str
    round: str
    agency: str
    base_dir: Path
    documents: tuple[DocumentSpec, ...]

    def missing_files(self) -> list[str]:
        return [d.file for d in self.documents if not d.path.is_file()]


def load_manifest(survey_dir: str | Path) -> SurveyManifest:
    """Load and validate ``manifest.yaml`` from a survey folder under data/raw."""
    base = Path(survey_dir).resolve()
    manifest_path = base / "manifest.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No manifest.yaml in {base}")

    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    required = ("survey_id", "survey_name", "round", "documents")
    missing = [k for k in required if not data.get(k)]
    if missing:
        raise ValueError(f"manifest.yaml missing required keys: {missing}")

    docs = []
    for entry in data["documents"]:
        doc_path = (base / entry["file"]).resolve()
        docs.append(
            DocumentSpec(
                document_id=entry["document_id"],
                file=entry["file"],
                title=entry["title"],
                version=entry["version"],
                effective_date=str(entry.get("effective_date", "")),
                issuer=entry.get("issuer", ""),
                language=entry.get("language", "en"),
                notes=entry.get("notes", ""),
                path=doc_path,
            )
        )
    if not docs:
        raise ValueError("manifest.yaml declares no documents")

    manifest = SurveyManifest(
        survey_id=data["survey_id"],
        survey_name=data["survey_name"],
        round=str(data["round"]),
        agency=data.get("agency", ""),
        base_dir=base,
        documents=tuple(docs),
    )
    if manifest.missing_files():
        raise FileNotFoundError(f"PDF files listed in manifest not found: {manifest.missing_files()}")
    return manifest
