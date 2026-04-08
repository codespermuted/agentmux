"""Router integration tests with mocked Anthropic client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentmux.config import HAIKU, SONNET, MuxConfig, Tier
from agentmux.router import AgentMux, UsageStats, _extract_prompt


# ── Fixtures ────────────────────────────────────────────────────────────────


@dataclass
class _FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 50


@dataclass
class _FakeTextBlock:
    type: str = "text"
    text: str = "Hello!"


@dataclass
class _FakeResponse:
    content: list[Any] = None  # type: ignore[assignment]
    usage: _FakeUsage = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.content is None:
            self.content = [_FakeTextBlock()]
        if self.usage is None:
            self.usage = _FakeUsage()


def _make_mux(verbose: bool = False) -> AgentMux:
    """Create an AgentMux with a mocked Anthropic client."""
    config = MuxConfig(verbose=verbose)
    with patch("agentmux.router.anthropic.AsyncAnthropic"):
        mux = AgentMux(config=config, api_key="test-key")
    mux.client = MagicMock()
    mux.client.messages = MagicMock()
    mux.client.messages.create = AsyncMock(return_value=_FakeResponse())
    return mux


# ── Model selection tests ───────────────────────────────────────────────────


def test_select_model_light() -> None:
    mux = _make_mux()
    model_id = mux._select_model(Tier.LIGHT)
    assert model_id == HAIKU.model_id


def test_select_model_medium() -> None:
    mux = _make_mux()
    model_id = mux._select_model(Tier.MEDIUM)
    assert model_id == SONNET.model_id


def test_select_model_heavy() -> None:
    mux = _make_mux()
    model_id = mux._select_model(Tier.HEAVY)
    assert model_id == SONNET.model_id


def test_select_model_with_override() -> None:
    mux = _make_mux()
    model_id = mux._select_model(Tier.LIGHT, tier_override=Tier.HEAVY)
    assert model_id == SONNET.model_id


# ── Route tests ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_route_light_task() -> None:
    mux = _make_mux()
    messages = [{"role": "user", "content": "cat README.md"}]
    response = await mux.route(messages)

    assert response.content[0].text == "Hello!"
    # Should have called the API with Haiku
    call_kwargs = mux.client.messages.create.call_args
    assert HAIKU.model_id in call_kwargs.kwargs["model"]


@pytest.mark.asyncio
async def test_route_heavy_task() -> None:
    mux = _make_mux()
    messages = [{"role": "user", "content": "refactor the authentication module"}]
    response = await mux.route(messages)

    assert response is not None
    call_kwargs = mux.client.messages.create.call_args
    assert SONNET.model_id in call_kwargs.kwargs["model"]


@pytest.mark.asyncio
async def test_route_with_system_and_tools() -> None:
    mux = _make_mux()
    messages = [{"role": "user", "content": "git status"}]
    tools = [{"name": "bash", "description": "run bash", "input_schema": {"type": "object"}}]

    await mux.route(messages, system="You are helpful.", tools=tools)

    call_kwargs = mux.client.messages.create.call_args.kwargs
    assert call_kwargs["system"] == "You are helpful."
    assert call_kwargs["tools"] == tools


@pytest.mark.asyncio
async def test_route_passes_extra_kwargs() -> None:
    mux = _make_mux()
    messages = [{"role": "user", "content": "git log"}]

    await mux.route(messages, temperature=0.5)

    call_kwargs = mux.client.messages.create.call_args.kwargs
    assert call_kwargs["temperature"] == 0.5


# ── Usage tracking tests ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_usage_tracking() -> None:
    mux = _make_mux()
    messages = [{"role": "user", "content": "cat main.py"}]

    await mux.route(messages)

    assert len(mux.stats.records) == 1
    record = mux.stats.records[0]
    assert record.tier == Tier.LIGHT
    assert record.model_used == HAIKU.model_id
    assert record.input_tokens == 100
    assert record.output_tokens == 50


@pytest.mark.asyncio
async def test_usage_cost_calculation() -> None:
    mux = _make_mux()
    messages = [{"role": "user", "content": "cat main.py"}]

    await mux.route(messages)

    record = mux.stats.records[0]
    # Haiku: (100/1M)*0.80 + (50/1M)*4.00 = 0.00008 + 0.0002 = 0.00028
    expected_actual = HAIKU.estimate_cost(100, 50)
    assert abs(record.actual_cost - expected_actual) < 1e-10
    # Baseline (Sonnet): (100/1M)*3.00 + (50/1M)*15.00
    expected_baseline = SONNET.estimate_cost(100, 50)
    assert abs(record.baseline_cost - expected_baseline) < 1e-10
    # Actual < baseline → savings
    assert record.actual_cost < record.baseline_cost


@pytest.mark.asyncio
async def test_savings_percentage() -> None:
    mux = _make_mux()
    # Two LIGHT requests
    for _ in range(2):
        await mux.route([{"role": "user", "content": "cat foo.py"}])

    assert mux.stats.savings_pct > 0
    assert len(mux.stats.records) == 2


def test_usage_stats_empty() -> None:
    stats = UsageStats()
    assert stats.total_actual_cost == 0.0
    assert stats.savings_pct == 0.0
    assert "No requests" in stats.summary()


def test_usage_stats_summary() -> None:
    stats = UsageStats()
    from agentmux.router import UsageRecord

    stats.records.append(
        UsageRecord(
            tier=Tier.LIGHT,
            model_used=HAIKU.model_id,
            input_tokens=1000,
            output_tokens=500,
            actual_cost=0.003,
            baseline_cost=0.01,
            latency_ms=150.0,
        )
    )
    summary = stats.summary()
    assert "Savings:" in summary
    assert "LIGHT=1" in summary


# ── Prompt extraction ───────────────────────────────────────────────────────


def test_extract_prompt_simple() -> None:
    messages = [{"role": "user", "content": "hello world"}]
    assert _extract_prompt(messages) == "hello world"


def test_extract_prompt_multipart() -> None:
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "read"},
            {"type": "text", "text": "this file"},
        ]},
    ]
    assert _extract_prompt(messages) == "read this file"


def test_extract_prompt_uses_last_user_message() -> None:
    messages = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "cat foo.py"},
    ]
    assert _extract_prompt(messages) == "cat foo.py"


def test_extract_prompt_empty() -> None:
    assert _extract_prompt([]) == ""
    assert _extract_prompt([{"role": "assistant", "content": "hi"}]) == ""
