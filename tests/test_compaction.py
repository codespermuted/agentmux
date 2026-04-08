"""Compaction strategy tests."""

from __future__ import annotations

from agentmux.compaction import (
    CompactionResult,
    _dedup_code_blocks,
    _summarize_old_turns,
    _truncate_tool_results,
    compact,
)


# ── Tool result truncation ──────────────────────────────────────────────────


def test_truncate_long_tool_result() -> None:
    long_output = "x" * 2000
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": long_output,
                }
            ],
        }
    ]
    result = _truncate_tool_results(messages)
    block = result[0]["content"][0]
    assert len(block["content"]) < len(long_output)
    assert block["content"].endswith("[truncated]")
    assert block["content"].startswith("x" * 500)


def test_truncate_preserves_short_tool_result() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": "OK",
                }
            ],
        }
    ]
    result = _truncate_tool_results(messages)
    assert result[0]["content"][0]["content"] == "OK"


def test_truncate_preserves_error_tool_result() -> None:
    long_error = "E" * 2000
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": long_error,
                    "is_error": True,
                }
            ],
        }
    ]
    result = _truncate_tool_results(messages)
    # Errors should NOT be truncated
    assert result[0]["content"][0]["content"] == long_error


def test_truncate_does_not_touch_user_text_messages() -> None:
    messages = [{"role": "user", "content": "a" * 2000}]
    result = _truncate_tool_results(messages)
    assert result[0]["content"] == "a" * 2000


# ── Code block deduplication ────────────────────────────────────────────────


def _make_code_block(code: str) -> str:
    return f"```python\n{code}\n```"


def test_dedup_replaces_duplicate_code_blocks() -> None:
    code = "def foo():\n    return 42\n" * 5  # long enough
    block = _make_code_block(code)
    messages = [
        {"role": "assistant", "content": f"Here is the code:\n{block}"},
        {"role": "assistant", "content": f"Same code again:\n{block}"},
    ]
    result = _dedup_code_blocks(messages)
    # First occurrence preserved
    assert "def foo" in result[0]["content"]
    # Second occurrence replaced
    assert "[duplicate of previously shown code]" in result[1]["content"]
    assert "def foo" not in result[1]["content"]


def test_dedup_preserves_unique_blocks() -> None:
    block_a = _make_code_block("def a():\n    return 1\n" * 4)
    block_b = _make_code_block("def b():\n    return 2\n" * 4)
    messages = [
        {"role": "assistant", "content": block_a},
        {"role": "assistant", "content": block_b},
    ]
    result = _dedup_code_blocks(messages)
    assert "def a" in result[0]["content"]
    assert "def b" in result[1]["content"]


def test_dedup_ignores_short_blocks() -> None:
    short_block = "```\nx=1\n```"
    messages = [
        {"role": "assistant", "content": short_block},
        {"role": "assistant", "content": short_block},
    ]
    result = _dedup_code_blocks(messages)
    # Both should be preserved (too short to dedup)
    assert result[0]["content"] == short_block
    assert result[1]["content"] == short_block


# ── Old turn summarization ─────────────────────────────────────────────────


def test_summarize_no_change_when_few_messages() -> None:
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    result = _summarize_old_turns(messages, keep_recent=6)
    assert len(result) == 2
    assert result[0]["content"] == "hello"
    assert result[1]["content"] == "hi"


def test_summarize_old_turns_summarized() -> None:
    messages = [
        {"role": "user", "content": f"message {i}"} if i % 2 == 0
        else {"role": "assistant", "content": f"response {i}"}
        for i in range(10)
    ]
    result = _summarize_old_turns(messages, keep_recent=4)
    # Should be 1 summary + 4 recent = 5
    assert len(result) == 5
    assert "[Earlier conversation summarized]" in result[0]["content"]


def test_summarize_recent_turns_preserved_verbatim() -> None:
    messages = [
        {"role": "user", "content": "old msg"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "old msg 2"},
        {"role": "assistant", "content": "old reply 2"},
        {"role": "user", "content": "recent question"},
        {"role": "assistant", "content": "recent answer"},
    ]
    result = _summarize_old_turns(messages, keep_recent=2)
    # Last 2 messages preserved exactly
    assert result[-1]["content"] == "recent answer"
    assert result[-2]["content"] == "recent question"


# ── Full pipeline ───────────────────────────────────────────────────────────


def test_compact_full_pipeline_saves_tokens() -> None:
    code = "def process():\n    data = load()\n    return transform(data)\n" * 5
    block = _make_code_block(code)

    messages = []
    # 10 old turns with duplicate code and long tool results
    for i in range(10):
        messages.append({"role": "user", "content": f"do step {i}"})
        messages.append({"role": "assistant", "content": f"result {i}\n{block}"})
    # Add a long tool result
    messages.append({
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "output " * 500}
        ],
    })
    messages.append({"role": "assistant", "content": f"final\n{block}"})

    result = compact(messages, keep_recent=6)
    assert isinstance(result, CompactionResult)
    assert result.savings_pct > 0
    assert result.compacted_tokens < result.original_tokens
    assert len(result.messages) < len(messages)


def test_compact_does_not_mutate_original() -> None:
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]
    original_copy = [dict(m) for m in messages]
    compact(messages, keep_recent=6)
    assert messages == original_copy


def test_compact_empty_messages() -> None:
    result = compact([], keep_recent=6)
    assert result.messages == []
    assert result.savings_pct == 0.0


def test_compaction_result_savings_pct() -> None:
    r = CompactionResult(messages=[], original_tokens=100, compacted_tokens=60)
    assert r.savings_pct == 40.0


def test_compaction_result_zero_original() -> None:
    r = CompactionResult(messages=[], original_tokens=0, compacted_tokens=0)
    assert r.savings_pct == 0.0
