"""AgentMux router: classify → select model → call Anthropic API → track usage."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import anthropic

from .classifier import ClassificationResult, classify_rule_based, classify_with_llm
from .config import MuxConfig, Tier


@dataclass
class UsageRecord:
    """A single request's usage data."""

    tier: Tier
    model_used: str
    input_tokens: int
    output_tokens: int
    actual_cost: float
    baseline_cost: float
    latency_ms: float


@dataclass
class UsageStats:
    """Aggregate usage statistics across multiple requests."""

    records: list[UsageRecord] = field(default_factory=list)

    @property
    def total_actual_cost(self) -> float:
        return sum(r.actual_cost for r in self.records)

    @property
    def total_baseline_cost(self) -> float:
        return sum(r.baseline_cost for r in self.records)

    @property
    def savings_pct(self) -> float:
        if self.total_baseline_cost == 0:
            return 0.0
        return (1 - self.total_actual_cost / self.total_baseline_cost) * 100

    @property
    def tier_breakdown(self) -> dict[Tier, int]:
        counts: dict[Tier, int] = {t: 0 for t in Tier}
        for r in self.records:
            counts[r.tier] += 1
        return counts

    def summary(self) -> str:
        """Human-readable usage summary."""
        n = len(self.records)
        if n == 0:
            return "No requests recorded."
        breakdown = self.tier_breakdown
        lines = [
            f"Requests: {n}",
            f"Actual cost:   ${self.total_actual_cost:.6f}",
            f"Baseline cost: ${self.total_baseline_cost:.6f}",
            f"Savings:       {self.savings_pct:.1f}%",
            f"Tiers: LIGHT={breakdown[Tier.LIGHT]} MEDIUM={breakdown[Tier.MEDIUM]} HEAVY={breakdown[Tier.HEAVY]}",
        ]
        return "\n".join(lines)


class AgentMux:
    """Token-efficient model router for the Anthropic API.

    Classifies task complexity, routes to the cheapest capable model,
    and tracks usage/savings.
    """

    def __init__(
        self,
        config: MuxConfig | None = None,
        api_key: str | None = None,
    ) -> None:
        self.config = config or MuxConfig()
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.stats = UsageStats()

    async def classify(self, prompt: str) -> ClassificationResult:
        """Classify a prompt: rule-based first, LLM fallback if uncertain.

        Safety: if uncertain, always routes UP.
        """
        result = classify_rule_based(prompt)
        if result is not None and result.confidence >= 0.60:
            return result

        # LLM fallback
        return await classify_with_llm(
            prompt,
            client=self.client,
            model=self.config.classifier_model,
        )

    def _select_model(self, tier: Tier, tier_override: Tier | None = None) -> str:
        """Select the model ID for a given tier (or override)."""
        effective_tier = tier_override if tier_override is not None else tier
        spec = self.config.tier_map.get(effective_tier, self.config.fallback_model)
        return spec.model_id

    def _get_model_spec(self, model_id: str) -> Any:
        """Look up the ModelSpec for a model ID."""
        from .config import MODEL_TABLE
        return MODEL_TABLE.get(model_id, self.config.fallback_model)

    def _record_usage(
        self,
        tier: Tier,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
    ) -> UsageRecord:
        """Record usage and compute cost vs baseline."""
        spec = self._get_model_spec(model_id)
        actual_cost = spec.estimate_cost(input_tokens, output_tokens)
        baseline_cost = self.config.baseline_model.estimate_cost(input_tokens, output_tokens)

        record = UsageRecord(
            tier=tier,
            model_used=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            actual_cost=actual_cost,
            baseline_cost=baseline_cost,
            latency_ms=latency_ms,
        )
        self.stats.records.append(record)
        return record

    async def route(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int = 4096,
        tools: list[dict[str, Any]] | None = None,
        tier_override: Tier | None = None,
        **kwargs: Any,
    ) -> Any:
        """Route a request to the appropriate model.

        Mirrors anthropic client.messages.create() as closely as possible.
        """
        # Extract prompt for classification from the last user message
        prompt = _extract_prompt(messages)
        classification = await self.classify(prompt)
        model_id = self._select_model(classification.tier, tier_override)

        if self.config.verbose:
            print(f"[agentmux] tier={classification.tier.value} model={model_id} "
                  f"confidence={classification.confidence:.2f} reason={classification.reason}")

        # Build API call kwargs
        api_kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            **kwargs,
        }
        if system is not None:
            api_kwargs["system"] = system
        if tools is not None:
            api_kwargs["tools"] = tools

        t0 = time.monotonic()
        response = await self.client.messages.create(**api_kwargs)
        latency_ms = (time.monotonic() - t0) * 1000

        self._record_usage(
            tier=classification.tier,
            model_id=model_id,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
        )
        return response

    async def route_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int = 4096,
        tools: list[dict[str, Any]] | None = None,
        tier_override: Tier | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Route a streaming request to the appropriate model.

        Yields events from the Anthropic streaming API.
        """
        prompt = _extract_prompt(messages)
        classification = await self.classify(prompt)
        model_id = self._select_model(classification.tier, tier_override)

        if self.config.verbose:
            print(f"[agentmux] stream tier={classification.tier.value} model={model_id}")

        api_kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            **kwargs,
        }
        if system is not None:
            api_kwargs["system"] = system
        if tools is not None:
            api_kwargs["tools"] = tools

        t0 = time.monotonic()
        input_tokens = 0
        output_tokens = 0

        async with self.client.messages.stream(**api_kwargs) as stream:
            async for event in stream:
                yield event

            # After stream completes, get final message for usage
            final = await stream.get_final_message()
            input_tokens = final.usage.input_tokens
            output_tokens = final.usage.output_tokens

        latency_ms = (time.monotonic() - t0) * 1000
        self._record_usage(
            tier=classification.tier,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )


def _extract_prompt(messages: list[dict[str, Any]]) -> str:
    """Extract the text content from the last user message for classification."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    block["text"]
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                return " ".join(parts)
    return ""
