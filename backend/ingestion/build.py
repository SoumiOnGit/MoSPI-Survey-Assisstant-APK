"""Ingestion orchestrator (milestone M2).

Usage (from repo root):
    python -m backend.ingestion.build --survey cpi_2024

Pipeline per document: extract -> clean -> structure -> chunk -> write outputs.

Outputs under data/processed/<survey_id>/:
    pages.jsonl     per-page cleaned text + flags (QA, search fallback)
    chunks.jsonl    semantic chunks with full metadata (FR-03)
    qa_report.md    human-verifiable extraction report (FR-01 QA)
    build_meta.json build parameters + counts (traceability, FR-03/FR-12)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .chunk import ChunkStats, build_chunks
from .clean import clean_pages, page_text
from .extract import extract_pages
from .manifest import DocumentSpec, SurveyManifest, load_manifest
from .structure import StructureResult, build_segments

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_survey(survey_id: str, data_root: Path | None = None) -> Path:
    data_root = data_root or (REPO_ROOT / "data")
    survey_dir = data_root / "raw" / survey_id
    out_dir = data_root / "processed" / survey_id
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(survey_dir)
    print(f"Survey: {manifest.survey_name} ({manifest.survey_id}) | round: {manifest.round}")

    all_pages_rows: list[dict] = []
    all_chunks: list[dict] = []
    doc_reports: list[dict] = []

    for doc in manifest.documents:
        print(f"\nDocument: {doc.document_id} — {doc.file}")
        pages = extract_pages(doc.path)
        cleaned = clean_pages(pages)
        structure = build_segments(cleaned)
        chunks, cstats = build_chunks(structure, manifest, doc)

        # --- per-page records (QA + fallback search) ---
        image_only_pages, thin_pages, table_pages = [], [], []
        for p, cp in zip(pages, cleaned):
            text = page_text(cp)
            flags = []
            if cp.is_image_only:
                flags.append("image_only")
                image_only_pages.append(p.pdf_page)
            elif p.char_count < 200:
                flags.append("thin_text")
                thin_pages.append(p.pdf_page)
            if p.tables:
                flags.append("tables")
                table_pages.append(p.pdf_page)
            all_pages_rows.append({
                "document_id": doc.document_id,
                "pdf_page": p.pdf_page,
                "printed_page": p.printed_page,
                "n_chars": len(text),
                "n_images": p.n_images,
                "n_tables": len(p.tables),
                "flags": flags,
                "text": text,
            })

        # --- printed page offset check (numeric pages only; letter-style
        # pages like "A-1" are counted separately) ---
        offsets: dict[int, int] = {}
        letter_pages = 0
        for p in pages:
            if isinstance(p.printed_page, int):
                off = p.printed_page - p.pdf_page
                offsets[off] = offsets.get(off, 0) + 1
            elif isinstance(p.printed_page, str):
                letter_pages += 1
        dominant_offset = max(offsets.items(), key=lambda kv: kv[1]) if offsets else (None, 0)

        pages_without_printed = [p.pdf_page for p in pages if p.printed_page is None]

        doc_report = {
            "document_id": doc.document_id,
            "file": doc.file,
            "sha256": _sha256(doc.path),
            "n_pages": len(pages),
            "body_size_pt": structure.body_size,
            "n_segments": len(structure.segments),
            "n_chunks": len(chunks),
            "chunk_stats": {
                "total": cstats.total, "by_kind": cstats.by_kind,
                "max_chars": cstats.max_chars, "oversized_splits": cstats.oversized_splits,
            },
            "chapters": [{"title": t, "printed_page": pg} for t, pg in structure.chapters],
            "image_only_pages": image_only_pages,
            "thin_text_pages": thin_pages,
            "table_pages": table_pages,
            "printed_page_offset": {"offset": dominant_offset[0], "pages": dominant_offset[1]},
            "letter_printed_pages": letter_pages,
            "pages_without_printed_page": pages_without_printed,
        }
        doc_reports.append(doc_report)
        all_chunks.extend(c.to_dict() for c in chunks)

        _print_doc_summary(doc_report)

    # --- write outputs ---
    pages_path = out_dir / "pages.jsonl"
    with open(pages_path, "w", encoding="utf-8") as f:
        for row in all_pages_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    chunks_path = out_dir / "chunks.jsonl"
    with open(chunks_path, "w", encoding="utf-8") as f:
        for row in all_chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    qa_path = out_dir / "qa_report.md"
    qa_path.write_text(_render_qa_report(manifest, doc_reports), encoding="utf-8")

    meta = {
        "survey_id": manifest.survey_id,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline": "backend.ingestion v1 (extract/clean/structure/chunk)",
        "documents": doc_reports,
        "totals": {
            "pages": len(all_pages_rows),
            "chunks": len(all_chunks),
            "chunks_by_kind": _count_by(all_chunks, "kind"),
        },
    }
    (out_dir / "build_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n=== Build complete: {len(all_pages_rows)} pages, {len(all_chunks)} chunks ===")
    print(f"Outputs: {out_dir}")
    return out_dir


def _count_by(rows: list[dict], key: str) -> dict:
    out: dict = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return out


def _print_doc_summary(r: dict) -> None:
    off = r["printed_page_offset"]
    print(f"  pages: {r['n_pages']} | body font: {r['body_size_pt']}pt | segments: {r['n_segments']} | chunks: {r['n_chunks']}")
    print(f"  chapters detected: {len(r['chapters'])} | tables on pages: {r['table_pages']}")
    print(f"  image-only pages: {r['image_only_pages']} | thin-text pages: {r['thin_text_pages']}")
    print(f"  printed-page offset: {off['offset']} on {off['pages']} pages"
          f" | letter-style pages: {r.get('letter_printed_pages', 0)}")
    if r["pages_without_printed_page"]:
        print(f"  pages without printed number: {r['pages_without_printed_page']}")
    by = r["chunk_stats"]["by_kind"]
    print(f"  chunk kinds: {by} | max chunk: {r['chunk_stats']['max_chars']} chars | oversized splits: {r['chunk_stats']['oversized_splits']}")


def _render_qa_report(manifest: SurveyManifest, doc_reports: list[dict]) -> str:
    lines = [
        f"# Extraction QA Report — {manifest.survey_name}",
        "",
        f"- **Survey ID:** {manifest.survey_id}",
        f"- **Round:** {manifest.round}",
        f"- **Built (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "Check each item below against the original PDF, **especially tables and "
        "exception clauses** (PRD FR-01, milestone M1/M2).",
        "",
    ]
    for r in doc_reports:
        off = r["printed_page_offset"]
        lines += [
            f"## {r['document_id']} — `{r['file']}`",
            "",
            f"- SHA-256: `{r['sha256'][:16]}…`",
            f"- Pages: {r['n_pages']} | body font: {r['body_size_pt']}pt | chunks: {r['n_chunks']}",
            f"- Printed-page offset (printed − pdf): **{off['offset']}** on {off['pages']} pages",
            f"- Letter-style printed pages (e.g. A-1): {r.get('letter_printed_pages', 0)}",
            f"- Pages without printed page number: {r['pages_without_printed_page'] or 'none'}",
            "",
            "### Chapters detected",
            "",
            "| Chapter | Printed page |",
            "|---|---|",
        ]
        lines += [f"| {c['title']} | {c['printed_page']} |" for c in r["chapters"]]
        lines += [
            "",
            "### Manual verification checklist",
            "",
            "| Item | Pages (pdf) | Status |",
            "|---|---|---|",
            f"| Image-only pages (content NOT in text layer) | {r['image_only_pages'] or 'none'} | ☐ reviewed |",
            f"| Thin-text pages | {r['thin_text_pages'] or 'none'} | ☐ reviewed |",
            f"| Pages with tables (compare rows/cells to original) | {r['table_pages'] or 'none'} | ☐ reviewed |",
            "",
            "### Sample spot-checks",
            "",
            "Open the original PDF at the pages above and compare against "
            "`pages.jsonl` (field `text`) for the same pdf_page.",
            "",
        ]
    lines += [
        "## Sign-off",
        "",
        "- [ ] All flagged pages reviewed against the original PDF",
        "- [ ] Tables verified cell-by-cell on sampled pages",
        "- [ ] Exception clauses (e.g. 'should not be regarded as…') verified intact",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build knowledge base for a survey")
    parser.add_argument("--survey", required=True, help="survey id (folder under data/raw/)")
    parser.add_argument("--data-root", default=None, help="override data root (default: <repo>/data)")
    args = parser.parse_args(argv)
    try:
        build_survey(args.survey, Path(args.data_root) if args.data_root else None)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
