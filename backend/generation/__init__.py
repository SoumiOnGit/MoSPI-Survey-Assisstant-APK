"""M4: answer generation over retrieved passages (local Ollama only)."""

from .ollama_client import GenerationTimeout, ModelUnavailable, OllamaClient
from .pipeline import RagPipeline
from .prompts import PROMPT_VERSION, build_messages, parse_answer

__all__ = [
    "GenerationTimeout",
    "ModelUnavailable",
    "OllamaClient",
    "PROMPT_VERSION",
    "RagPipeline",
    "build_messages",
    "parse_answer",
]
