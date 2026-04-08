"""Optional Agent SDK wrapper — mux_query() and recommend_model()."""

from __future__ import annotations

from typing import Any

from .classifier import classify_rule_based
from .config import MuxConfig, Tier
from .router import AgentMux

try:
    import claude_agent_sdk  # type: ignore[import-untyped]

    _HAS_SDK = True
except ImportError:
    _HAS_SDK = False


def _require_sdk() -> None:
    if not _HAS_SDK:
        raise ImportError(
            "claude-agent-sdk is required for mux_query(). "
            "Install it with: pip install claude-agent-sdk"
        )


async def mux_query(
    prompt: str,
    *,
    options: dict[str, Any] | None = None,
    config: MuxConfig | None = None,
    api_key: str | None = None,
) -> Any:
    """Drop-in replacement for claude_agent_sdk.query() with model routing.

    Classifies the prompt, selects the cheapest capable model, and
    delegates to the Agent SDK.

    Args:
        prompt: The user's task prompt.
        options: Additional options forwarded to claude_agent_sdk.query().
        config: MuxConfig for tier→model mapping. Uses defaults if None.
        api_key: Anthropic API key. Falls back to ANTHROPIC_API_KEY env var.

    Returns:
        The Agent SDK query result.

    Raises:
        ImportError: If claude-agent-sdk is not installed.
    """
    _require_sdk()

    cfg = config or MuxConfig()
    mux = AgentMux(config=cfg, api_key=api_key)
    classification = await mux.classify(prompt)
    model_id = mux._select_model(classification.tier)

    query_options = dict(options or {})
    query_options["model"] = model_id

    return claude_agent_sdk.query(prompt, **query_options)  # type: ignore[union-attr]


def recommend_model(
    prompt: str,
    config: MuxConfig | None = None,
) -> dict[str, Any]:
    """Classify a prompt and return the recommended model info.

    Does NOT call the API — rule-based only (free, <1ms).
    Returns tier, model, and estimated cost info.

    Args:
        prompt: The user's task prompt.
        config: MuxConfig for tier→model mapping. Uses defaults if None.

    Returns:
        Dict with keys: tier, model_id, input_cost_per_mtok,
        output_cost_per_mtok, confidence, reason, needs_llm_fallback.
    """
    cfg = config or MuxConfig()
    result = classify_rule_based(prompt)

    if result is None:
        # Uncertain — report that LLM fallback is needed, default to fallback model
        spec = cfg.fallback_model
        return {
            "tier": None,
            "model_id": spec.model_id,
            "input_cost_per_mtok": spec.input_cost_per_mtok,
            "output_cost_per_mtok": spec.output_cost_per_mtok,
            "confidence": 0.0,
            "reason": "uncertain — LLM fallback recommended",
            "needs_llm_fallback": True,
        }

    spec = cfg.tier_map[result.tier]
    return {
        "tier": result.tier.value,
        "model_id": spec.model_id,
        "input_cost_per_mtok": spec.input_cost_per_mtok,
        "output_cost_per_mtok": spec.output_cost_per_mtok,
        "confidence": result.confidence,
        "reason": result.reason,
        "needs_llm_fallback": False,
    }
