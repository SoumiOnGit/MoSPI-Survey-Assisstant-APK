"""Stage 3 deterministic survey-rule engine (controlled pilot).

Public entry points:

* :func:`load_rules` - strict JSON registry with index-backed provenance;
* :class:`RuleEngine` - request-scoped selection, fact extraction and
  three-state evaluation;
* :func:`evaluate_expression` / :func:`validate_expression` - closed typed AST.
"""

from .expression import (ExpressionError, evaluate_expression,
                         expression_fact_keys, validate_expression)
from .facts import Fact, FactExtraction, FactSet, extract_facts
from .integration import RuleEngine
from .model import (CONFLICT_TYPES, ConditionOutcome, Conflict,
                    ExceptionOutcome, Rule, RuleEvaluation, SourceSpan)
from .registry import (RuleRegistry, RuleRegistryError, load_registry,
                       verify_rule_sources)

__all__ = [
    "CONFLICT_TYPES",
    "ConditionOutcome",
    "Conflict",
    "ExceptionOutcome",
    "ExpressionError",
    "Fact",
    "FactExtraction",
    "FactSet",
    "Rule",
    "RuleEngine",
    "RuleEvaluation",
    "RuleRegistry",
    "RuleRegistryError",
    "SourceSpan",
    "evaluate_expression",
    "expression_fact_keys",
    "extract_facts",
    "load_registry",
    "validate_expression",
    "verify_rule_sources",
]


def load_rules(path, chunk_lookup, *, strict: bool = False):
    """Alias kept for scripts that read naturally as ``load_rules``."""
    return load_registry(path, chunk_lookup, strict=strict)
