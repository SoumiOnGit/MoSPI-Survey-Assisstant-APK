"""BM25 keyword index over chunk text.

Why not just semantic search: field investigators look up exact things —
"Q7.2", "6.14", "Schedule 0.0", "Block 11b", official item names. The
tokenizer therefore preserves dot-joined codes and numbers while splitting
hyphens/slashes ("imputed-value" -> ["imputed", "value"]).

BM25Okapi (rank_bm25) is pure Python, deterministic, and rebuilds in
milliseconds for corpora of this size.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

# Tokens keep dots (q7.2, 3.12.2.1) but split on hyphens/slashes/commas.
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.]*[a-z0-9]|[a-z0-9]")

KEYWORD_FILE = "keyword.pkl"


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class KeywordIndex:
    """BM25 over chunk bodies; row order must match the VectorIndex."""

    def __init__(self, rows: list[dict]):
        from rank_bm25 import BM25Okapi

        self.rows = rows
        self._corpus = [tokenize(r["body"]) for r in rows]
        self._bm25 = BM25Okapi(self._corpus)

    def __len__(self) -> int:
        return len(self.rows)

    def search(
        self,
        query: str,
        top_k: int = 40,
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """(row_index, bm25_score) for the best matches, best first.

        `allowed` restricts to row indices (e.g. one survey); scores <= 0
        mean no term matched — those rows are dropped.
        """
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")
        out: list[tuple[int, float]] = []
        for idx in order:
            if scores[idx] <= 0:
                break
            i = int(idx)
            if allowed is not None and i not in allowed:
                continue
            out.append((i, float(scores[idx])))
            if len(out) >= top_k:
                break
        return out

    # --- persistence -----------------------------------------------------

    def save(self, index_dir: str | Path) -> Path:
        path = Path(index_dir) / KEYWORD_FILE
        with open(path, "wb") as f:
            pickle.dump({"rows": self.rows, "corpus": self._corpus}, f)
        return path

    @classmethod
    def load(cls, index_dir: str | Path) -> "KeywordIndex":
        """Rebuild BM25 from the stored tokenized corpus (fast, no re-tokenizing)."""
        from rank_bm25 import BM25Okapi

        with open(Path(index_dir) / KEYWORD_FILE, "rb") as f:
            data = pickle.load(f)
        obj = cls.__new__(cls)
        obj.rows = data["rows"]
        obj._corpus = data["corpus"]
        obj._bm25 = BM25Okapi(obj._corpus)
        return obj


# numpy is needed by search(); imported here to keep tokenize importable
# without it in constrained contexts.
import numpy as np  # noqa: E402
