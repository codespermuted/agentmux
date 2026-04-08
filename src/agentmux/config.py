"""Tier enum, ModelSpec, cost table, and MuxConfig."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


class Tier(enum.Enum):
    """Task complexity tier."""

    LIGHT = "light"
    MEDIUM = "medium"
    HEAVY = "heavy"


@dataclass(frozen=True)
class ModelSpec:
    """Specification and pricing for an Anthropic model."""

    model_id: str
    input_cost_per_mtok: float
    output_cost_per_mtok: float
    cache_read_cost_per_mtok: float
    cache_write_cost_per_mtok: float = 0.0
    max_context: int = 200_000

    def estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        """Estimate cost in dollars for a given token usage."""
        return (
            (input_tokens / 1_000_000) * self.input_cost_per_mtok
            + (output_tokens / 1_000_000) * self.output_cost_per_mtok
            + (cache_read_tokens / 1_000_000) * self.cache_read_cost_per_mtok
            + (cache_write_tokens / 1_000_000) * self.cache_write_cost_per_mtok
        )


# ── Cost table (2026-04 pricing) ────────────────────────────────────────────

HAIKU = ModelSpec(
    model_id="claude-haiku-4-5-20251001",
    input_cost_per_mtok=0.80,
    output_cost_per_mtok=4.00,
    cache_read_cost_per_mtok=0.08,
)

SONNET = ModelSpec(
    model_id="claude-sonnet-4-6-20260320",
    input_cost_per_mtok=3.00,
    output_cost_per_mtok=15.00,
    cache_read_cost_per_mtok=0.30,
)

OPUS = ModelSpec(
    model_id="claude-opus-4-6-20260320",
    input_cost_per_mtok=15.00,
    output_cost_per_mtok=75.00,
    cache_read_cost_per_mtok=1.50,
)

MODEL_TABLE: dict[str, ModelSpec] = {
    spec.model_id: spec for spec in (HAIKU, SONNET, OPUS)
}


# ── Config ──────────────────────────────────────────────────────────────────

DEFAULT_TIER_MAP: dict[Tier, ModelSpec] = {
    Tier.LIGHT: HAIKU,
    Tier.MEDIUM: SONNET,
    Tier.HEAVY: SONNET,
}


@dataclass
class MuxConfig:
    """Configuration for AgentMux routing."""

    tier_map: dict[Tier, ModelSpec] = field(default_factory=lambda: dict(DEFAULT_TIER_MAP))
    fallback_model: ModelSpec = field(default=SONNET)
    classifier_model: ModelSpec = field(default=HAIKU)
    baseline_model: ModelSpec = field(default=SONNET)
    verbose: bool = False

    @classmethod
    def for_sonnet_users(cls) -> MuxConfig:
        """Preset for Pro users: LIGHT=Haiku, MEDIUM=Sonnet, HEAVY=Sonnet."""
        return cls(
            tier_map={Tier.LIGHT: HAIKU, Tier.MEDIUM: SONNET, Tier.HEAVY: SONNET},
            baseline_model=SONNET,
        )

    @classmethod
    def for_opus_users(cls) -> MuxConfig:
        """Preset for Max users: LIGHT=Haiku, MEDIUM=Sonnet, HEAVY=Opus."""
        return cls(
            tier_map={Tier.LIGHT: HAIKU, Tier.MEDIUM: SONNET, Tier.HEAVY: OPUS},
            baseline_model=OPUS,
        )
