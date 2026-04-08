"""Agent SDK wrapper tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentmux.agent import _HAS_SDK, mux_query, recommend_model
from agentmux.config import HAIKU, SONNET, MuxConfig


# ── recommend_model (no API calls, always works) ───────────────────────────


def test_recommend_light_task() -> None:
    info = recommend_model("cat README.md")
    assert info["tier"] == "light"
    assert info["model_id"] == HAIKU.model_id
    assert info["needs_llm_fallback"] is False
    assert info["confidence"] > 0


def test_recommend_heavy_task() -> None:
    info = recommend_model("refactor the auth module")
    assert info["tier"] == "heavy"
    assert info["model_id"] == SONNET.model_id
    assert info["needs_llm_fallback"] is False


def test_recommend_uncertain_task() -> None:
    info = recommend_model("help me with this code")
    assert info["tier"] is None
    assert info["needs_llm_fallback"] is True
    assert info["confidence"] == 0.0
    assert info["model_id"] == SONNET.model_id  # fallback


def test_recommend_custom_config() -> None:
    from agentmux.config import OPUS, Tier

    cfg = MuxConfig(tier_map={Tier.LIGHT: HAIKU, Tier.MEDIUM: SONNET, Tier.HEAVY: OPUS})
    info = recommend_model("refactor the auth module", config=cfg)
    assert info["model_id"] == OPUS.model_id


def test_recommend_returns_cost_info() -> None:
    info = recommend_model("git status")
    assert "input_cost_per_mtok" in info
    assert "output_cost_per_mtok" in info
    assert info["input_cost_per_mtok"] == HAIKU.input_cost_per_mtok


def test_recommend_has_reason() -> None:
    info = recommend_model("lint this file")
    assert isinstance(info["reason"], str)
    assert len(info["reason"]) > 0


# ── mux_query (requires SDK) ──────────────────────────────────────────────


def test_mux_query_raises_without_sdk() -> None:
    if _HAS_SDK:
        pytest.skip("claude-agent-sdk is installed")
    with pytest.raises(ImportError, match="claude-agent-sdk"):
        import asyncio
        asyncio.get_event_loop().run_until_complete(mux_query("test"))


@pytest.mark.asyncio
async def test_mux_query_with_mocked_sdk() -> None:
    mock_sdk = MagicMock()
    mock_sdk.query.return_value = {"result": "ok"}

    with (
        patch("agentmux.agent._HAS_SDK", True),
        patch("agentmux.agent.claude_agent_sdk", mock_sdk, create=True),
        patch("agentmux.agent.AgentMux") as mock_mux_cls,
    ):
        mock_mux = MagicMock()
        mock_mux_cls.return_value = mock_mux

        from agentmux.classifier import ClassificationResult
        from agentmux.config import Tier

        mock_mux.classify = AsyncMock(
            return_value=ClassificationResult(
                tier=Tier.LIGHT, confidence=0.85, reason="test"
            )
        )
        mock_mux._select_model.return_value = HAIKU.model_id

        result = await mux_query("cat foo.py", options={"timeout": 30})

        mock_sdk.query.assert_called_once()
        call_kwargs = mock_sdk.query.call_args
        assert call_kwargs.args[0] == "cat foo.py"
        assert call_kwargs.kwargs["model"] == HAIKU.model_id
        assert call_kwargs.kwargs["timeout"] == 30
        assert result == {"result": "ok"}
