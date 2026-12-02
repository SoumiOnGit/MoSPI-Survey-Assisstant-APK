"""M5: evaluation suite — test-set loading, metrics, and report generation.

Ground truth is expressed as expected chunk ids (retrieval) and expected
answer status (generation), never as copied manual text.
"""

from .dataset import CATEGORIES, DatasetError, TestItem, load_dataset
from .metrics import (aggregate_retrieval, hit_at_k, reciprocal_rank,
                      score_generation)
from .runner import RunConfig, run_retrieval, build_report

__all__ = [
    "CATEGORIES",
    "DatasetError",
    "TestItem",
    "load_dataset",
    "aggregate_retrieval",
    "hit_at_k",
    "reciprocal_rank",
    "score_generation",
    "RunConfig",
    "run_retrieval",
    "build_report",
]
