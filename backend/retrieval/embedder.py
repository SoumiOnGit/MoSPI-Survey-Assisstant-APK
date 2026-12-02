"""Query/document embedding via Sentence Transformers (CPU-only).

Model choice (PRD constraints: 8GB RAM, no GPU, rupee 0): all-MiniLM-L6-v2 —
~90MB download, 384 dimensions, strong retrieval quality, milliseconds per
query on CPU. Loaded lazily so tooling that only needs `tokenize` or RRF
never pays the import cost; unit tests can duck-type any object with a
`model_name` attribute and an `encode(texts) -> ndarray` method.
"""

from __future__ import annotations

import os

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_embedder(model_name: str = DEFAULT_MODEL):
    """Return the embedder selected by ``MOSPI_EMBEDDING_BACKEND``.

    ``torch`` (default) keeps the local Sentence Transformers path. ``onnx``
    is for the 512 MB cloud instance, where torch does not fit; it runs the
    same exported weights through onnxruntime.
    """
    backend = os.environ.get("MOSPI_EMBEDDING_BACKEND", "torch").strip().lower()
    if backend == "onnx":
        from .onnx_embedder import OnnxEmbedder

        return OnnxEmbedder(model_name)
    if backend != "torch":
        raise ValueError(
            f"unknown MOSPI_EMBEDDING_BACKEND {backend!r}; expected torch or onnx"
        )
    return Embedder(model_name)


class Embedder:
    """Thin wrapper around a Sentence-Transformers model running on CPU."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover - environment dependent
                raise RuntimeError(
                    "sentence-transformers is not installed. Install with:\n"
                    "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                    "  pip install sentence-transformers"
                ) from e
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    @property
    def dimension(self) -> int:
        # transformers 5.x renamed the accessor; keep both working.
        get_dim = getattr(self.model, "get_embedding_dimension", None) or \
            self.model.get_sentence_embedding_dimension
        return int(get_dim())

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalized float32 embeddings, shape (len(texts), dim).

        Normalized vectors make inner product equal to cosine similarity,
        which FAISS IndexFlatIP then searches exactly (deterministic).
        """
        vecs = self.model.encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)
