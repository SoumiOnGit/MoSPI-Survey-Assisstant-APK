"""FAISS vector index over chunks (exact inner-product search).

IndexFlatIP over L2-normalized embeddings == exact cosine similarity search.
With ~500-5000 chunks this is microseconds-fast and fully deterministic
(no ANN approximation, no training step), satisfying the PRD's
reproducibility requirement.

Integrity: index_meta.json records the SHA-256 of every source chunks.jsonl.
Loading fails loudly if ingestion changed since the index was built, so a
stale index can never silently answer questions from outdated text.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

INDEX_DIR_DEFAULT = Path(__file__).resolve().parents[2] / "data" / "index" / "hybrid_v1"
CHUNKS_FILE = "chunks_meta.jsonl"
VECTORS_FILE = "vectors.faiss"
META_FILE = "index_meta.json"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_chunks_files(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Concatenate chunks.jsonl files; return (rows, per-file source records)."""
    rows: list[dict] = []
    sources: list[dict] = []
    for cf in paths:
        file_rows = [json.loads(l) for l in open(cf, encoding="utf-8") if l.strip()]
        rows.extend(file_rows)
        survey_id = file_rows[0]["survey_id"] if file_rows else cf.parent.name
        sources.append({
            "survey_id": survey_id,
            "chunks_file": str(cf),
            "sha256": sha256_file(cf),
            "n_chunks": len(file_rows),
        })
    return rows, sources


class VectorIndex:
    def __init__(self, rows: list[dict], vectors: np.ndarray,
                 model_name: str, sources: list[dict]):
        import faiss

        if len(rows) != vectors.shape[0]:
            raise ValueError(f"rows ({len(rows)}) and vectors ({vectors.shape}) misaligned")
        self.rows = rows
        self.model_name = model_name
        self.sources = sources
        self._faiss = faiss.IndexFlatIP(int(vectors.shape[1]))
        self._faiss.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self._build_survey_indexes()

    def _build_survey_indexes(self) -> None:
        """Build exact per-survey indexes mapped to global row positions."""
        import faiss

        grouped: dict[str, list[int]] = {}
        for global_i, row in enumerate(self.rows):
            survey_id = row.get("survey_id")
            if survey_id:
                grouped.setdefault(survey_id, []).append(global_i)

        self._survey_indexes: dict[str, tuple[object, np.ndarray]] = {}
        if not grouped:
            return

        vectors = self._faiss.reconstruct_n(0, self._faiss.ntotal)

        for survey_id, global_rows in grouped.items():
            mapping = np.asarray(global_rows, dtype=np.int64)
            survey_index = faiss.IndexFlatIP(self.dimension)
            survey_index.add(
                np.ascontiguousarray(vectors[mapping], dtype=np.float32)
            )
            self._survey_indexes[survey_id] = (survey_index, mapping)

    @classmethod
    def build(cls, chunks_files: list[Path], embedder) -> "VectorIndex":
        rows, sources = load_chunks_files(chunks_files)
        if not rows:
            raise ValueError("no chunks found in the given files")
        vectors = embedder.encode([r["body"] for r in rows])
        return cls(rows, vectors, embedder.model_name, sources)

    @property
    def ntotal(self) -> int:
        return self._faiss.ntotal

    @property
    def dimension(self) -> int:
        return self._faiss.d

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 40,
        survey_id: str | None = None,
    ) -> list[tuple[int, float]]:
        """Return global row indices, optionally searching only one survey."""
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)

        if survey_id is None:
            index = self._faiss
            mapping = None
        else:
            entry = self._survey_indexes.get(survey_id)
            if entry is None:
                raise ValueError(f"unknown survey_id {survey_id!r}")
            index, mapping = entry

        scores, idxs = index.search(q, min(top_k, index.ntotal))
        results = []
        for score, local_i in zip(scores[0], idxs[0]):
            if local_i < 0:
                continue
            global_i = int(local_i) if mapping is None else int(mapping[local_i])
            results.append((global_i, float(score)))
        return results

    def score_of(self, row_index: int, query_vec: np.ndarray) -> float:
        """Exact cosine similarity of one row against a query vector.

        Used when a specific chunk has to be included (e.g. the passage that
        defines a term) so it carries a real score, not a placeholder.
        """
        vec = np.asarray(self._faiss.reconstruct(int(row_index)),
                         dtype=np.float32).reshape(-1)
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        return float(np.dot(vec, q))

    # --- persistence -----------------------------------------------------

    def save(self, index_dir: str | Path) -> Path:
        import faiss

        d = Path(index_dir)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._faiss, str(d / VECTORS_FILE))
        with open(d / CHUNKS_FILE, "w", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "ntotal": self.ntotal,
            "sources": self.sources,
        }
        with open(d / META_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        return d

    @classmethod
    def load(cls, index_dir: str | Path, verify_sources: bool = True) -> "VectorIndex":
        import faiss

        d = Path(index_dir)
        with open(d / META_FILE, encoding="utf-8") as f:
            meta = json.load(f)
        index = faiss.read_index(str(d / VECTORS_FILE))
        with open(d / CHUNKS_FILE, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        if index.ntotal != len(rows) or meta["ntotal"] != len(rows):
            raise ValueError(
                f"index inconsistent: faiss={index.ntotal}, meta={meta['ntotal']}, rows={len(rows)}"
            )
        if verify_sources:
            for src in meta["sources"]:
                path = Path(src["chunks_file"])
                if path.is_file():
                    actual = sha256_file(path)
                    if actual != src["sha256"]:
                        raise ValueError(
                            f"chunks changed since index build: {path}\n"
                            f"  index sha: {src['sha256'][:16]}...  actual: {actual[:16]}...\n"
                            "  Rebuild: python scripts/build_index.py"
                        )
        obj = cls.__new__(cls)
        obj.rows = rows
        obj.model_name = meta["model_name"]
        obj.sources = meta["sources"]
        obj._faiss = index
        obj._build_survey_indexes()
        return obj


def index_version(vindex: VectorIndex) -> str:
    """Deterministic id of the loaded index: hash of the source chunks.jsonl
    digests recorded at build time. Reported in API provenance and
    evaluation reports so results are attributable to an exact corpus state.
    """
    blob = "|".join(f"{s['survey_id']}:{s['sha256']}" for s in vindex.sources)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]
