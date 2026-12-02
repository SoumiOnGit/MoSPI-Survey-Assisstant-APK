"""Phase M3: hybrid retrieval over ingested chunks.

- VectorIndex: FAISS exact inner-product search over Sentence-Transformer
  embeddings (semantic recall — matches paraphrases and problem descriptions).
- KeywordIndex: BM25 over a code-preserving tokenizer (exact terms, question
  numbers like Q7.2, clause numbers like 3.12.2.1).
- Retriever: reciprocal-rank-fusion of both, with per-survey filtering.
"""

from .embedder import DEFAULT_MODEL, Embedder
from .evidence import (EVIDENCE_TYPES, StructuredEvidence,
                       build_structured_evidence, classify_evidence_type,
                       structured_from_result)
from .hybrid import RetrievalPlan, Retriever, SearchResult, rrf_fuse
from .index import VectorIndex, sha256_file
from .keyword import KeywordIndex, tokenize
from .question_analysis import (PlanQuery, QueryVariant, QuestionAnalysis,
                                analyze_question, plan_queries)

__all__ = [
    "DEFAULT_MODEL",
    "EVIDENCE_TYPES",
    "Embedder",
    "KeywordIndex",
    "PlanQuery",
    "QueryVariant",
    "QuestionAnalysis",
    "RetrievalPlan",
    "Retriever",
    "SearchResult",
    "StructuredEvidence",
    "VectorIndex",
    "analyze_question",
    "build_structured_evidence",
    "classify_evidence_type",
    "plan_queries",
    "rrf_fuse",
    "sha256_file",
    "structured_from_result",
    "tokenize",
]
