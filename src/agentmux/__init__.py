"""agentmux — Token-efficient model router for Claude."""

from .agent import mux_query, recommend_model
from .classifier import ClassificationResult, classify_rule_based, classify_with_llm
from .compaction import CompactionResult, compact
from .config import (
    HAIKU,
    MODEL_TABLE,
    OPUS,
    SONNET,
    ModelSpec,
    MuxConfig,
    Tier,
)
from .router import AgentMux, UsageRecord, UsageStats

__all__ = [
    "AgentMux",
    "ClassificationResult",
    "CompactionResult",
    "HAIKU",
    "MODEL_TABLE",
    "ModelSpec",
    "MuxConfig",
    "OPUS",
    "SONNET",
    "Tier",
    "UsageRecord",
    "UsageStats",
    "classify_rule_based",
    "classify_with_llm",
    "compact",
    "mux_query",
    "recommend_model",
]
