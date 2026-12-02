"""Query embeddings through ONNX Runtime instead of PyTorch.

The cloud demo runs on a 512 MB instance where loading torch costs ~600 MB and
would be killed on the first question. This module runs the *same*
all-MiniLM-L6-v2 weights exported to ONNX (mean pooling + L2 normalisation,
identical to Sentence Transformers) with onnxruntime.

Tokenisation deliberately uses the low-level ``tokenizers`` Rust library and
the exported ``tokenizer.json`` rather than ``transformers.AutoTokenizer``:
importing ``transformers`` eagerly pulls in torch, which would re-introduce the
600 MB it is meant to avoid. ``tokenizer.json`` already carries the WordPiece
vocabulary, the [CLS]/[SEP] post-processor, and 256-token truncation.

The exported files live next to the repo under ``models/onnx/minilm`` by
default and can be relocated with ``MOSPI_ONNX_MODEL_DIR``. Nothing here is
used unless ``MOSPI_EMBEDDING_BACKEND=onnx``; the torch path stays the default
for local development and tests.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REPO_ROOT = Path(__file__).resolve().parents[2]


class OnnxEmbedder:
    """Drop-in replacement for :class:`Embedder` using onnxruntime."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        model_dir: str | Path | None = None,
        max_length: int = 256,
    ):
        self.model_name = model_name
        self.model_dir = Path(
            model_dir
            or os.environ.get("MOSPI_ONNX_MODEL_DIR")
            or REPO_ROOT / "models" / "onnx" / "minilm"
        )
        self.max_length = int(
            os.environ.get("MOSPI_ONNX_MAX_LENGTH", max_length)
        )
        self._session = None
        self._tokenizer = None
        self._input_names: tuple[str, ...] = ()

    # ------------------------------------------------------------- lifecycle
    def _load(self) -> None:
        if self._session is not None:
            return
        model_file = self.model_dir / "model.onnx"
        tokenizer_file = self.model_dir / "tokenizer.json"
        if not model_file.is_file():
            raise RuntimeError(
                f"ONNX embedding model not found at {model_file}. "
                "Set MOSPI_ONNX_MODEL_DIR to the exported model directory."
            )
        if not tokenizer_file.is_file():
            raise RuntimeError(
                f"ONNX tokenizer not found at {tokenizer_file}. "
                "The exported directory must contain tokenizer.json."
            )
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "onnxruntime and tokenizers are required for "
                "MOSPI_EMBEDDING_BACKEND=onnx"
            ) from exc

        options = ort.SessionOptions()
        # One thread keeps the resident set small; a query embedding takes
        # milliseconds even single-threaded.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_file),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = tuple(i.name for i in self._session.get_inputs())

        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._tokenizer = tokenizer

    @property
    def ready(self) -> bool:
        return self._session is not None

    @property
    def backend(self) -> str:
        return "onnx"

    # -------------------------------------------------------------- encoding
    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalised float32 embeddings, shape (len(texts), 384)."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        self._load()
        encodings = self._tokenizer.encode_batch(list(texts))
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention = np.array(
            [e.attention_mask for e in encodings], dtype=np.int64
        )

        feeds: dict[str, np.ndarray] = {}
        for name in self._input_names:
            if name == "input_ids":
                feeds[name] = input_ids
            elif name == "attention_mask":
                feeds[name] = attention
            elif name == "token_type_ids":
                feeds[name] = np.array(
                    [e.type_ids for e in encodings], dtype=np.int64
                )
            else:  # pragma: no cover - unexpected export
                feeds[name] = np.zeros_like(input_ids)

        hidden = self._session.run(["last_hidden_state"], feeds)[0]
        mask = attention.astype(np.float32)[..., None]
        summed = (hidden * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), 1e-9, None)
        pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norms, 1e-12, None)).astype(np.float32)
