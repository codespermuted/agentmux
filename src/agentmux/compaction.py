"""Conversation history compression via truncation, dedup, and summarization."""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

# Rough estimate: 1 token ≈ 4 characters
_CHARS_PER_TOKEN = 4

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_MIN_CODE_BLOCK_LEN = 80  # ignore short blocks (< ~20 tokens)
_TOOL_RESULT_MAX_CHARS = 500


@dataclass
class CompactionResult:
    """Result of compacting a conversation."""

    messages: list[dict[str, Any]]
    original_tokens: int
    compacted_tokens: int

    @property
    def savings_pct(self) -> float:
        """Percentage of tokens saved."""
        if self.original_tokens == 0:
            return 0.0
        return (1 - self.compacted_tokens / self.original_tokens) * 100


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough token estimate for a message list."""
    total_chars = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total_chars += len(block.get("text", ""))
                    total_chars += len(block.get("content", ""))
    return max(total_chars // _CHARS_PER_TOKEN, 1)


# ── Strategy 1: Tool result truncation ──────────────────────────────────────


def _truncate_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Truncate long successful tool results, keeping first 500 chars.

    Only touches assistant messages with tool_use content blocks whose
    results appear in subsequent tool_result user messages.
    User messages of role 'user' with non-tool content are never modified.
    """
    result = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        # Only process tool results (role=user with tool_result blocks)
        if role == "user" and isinstance(content, list):
            new_blocks = []
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and not block.get("is_error", False)
                ):
                    block_content = block.get("content", "")
                    if isinstance(block_content, str) and len(block_content) > _TOOL_RESULT_MAX_CHARS:
                        new_block = {**block, "content": block_content[:_TOOL_RESULT_MAX_CHARS] + "\n[truncated]"}
                        new_blocks.append(new_block)
                    else:
                        new_blocks.append(block)
                else:
                    new_blocks.append(block)
            result.append({**msg, "content": new_blocks})
        else:
            result.append(msg)
    return result


# ── Strategy 2: Code block deduplication ────────────────────────────────────


def _dedup_code_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace duplicate code blocks with a short placeholder.

    Only deduplicates blocks longer than _MIN_CODE_BLOCK_LEN chars.
    """
    seen_hashes: set[str] = set()
    result = []

    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            new_content = _dedup_in_text(content, seen_hashes)
            result.append({**msg, "content": new_content})
        elif isinstance(content, list):
            new_blocks = []
            for block in content:
                if isinstance(block, dict) and "text" in block:
                    new_text = _dedup_in_text(block["text"], seen_hashes)
                    new_blocks.append({**block, "text": new_text})
                else:
                    new_blocks.append(block)
            result.append({**msg, "content": new_blocks})
        else:
            result.append(msg)
    return result


def _dedup_in_text(text: str, seen: set[str]) -> str:
    """Replace duplicate code blocks within a text string."""
    def replacer(match: re.Match[str]) -> str:
        block = match.group(0)
        if len(block) < _MIN_CODE_BLOCK_LEN:
            return block
        h = hashlib.md5(block.encode(), usedforsecurity=False).hexdigest()
        if h in seen:
            return "[duplicate of previously shown code]"
        seen.add(h)
        return block

    return _CODE_BLOCK_RE.sub(replacer, text)


# ── Strategy 3: Old turn summarization ──────────────────────────────────────


def _summarize_old_turns(
    messages: list[dict[str, Any]],
    keep_recent: int = 6,
) -> list[dict[str, Any]]:
    """Replace old messages (beyond keep_recent) with a single summary.

    Preserves the most recent `keep_recent` messages verbatim.
    """
    if len(messages) <= keep_recent:
        return list(messages)

    old = messages[: len(messages) - keep_recent]
    recent = messages[len(messages) - keep_recent :]

    # Build a simple summary of old turns
    summary_parts: list[str] = []
    for msg in old:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if isinstance(content, str):
            preview = content[:120].replace("\n", " ")
        elif isinstance(content, list):
            texts = [
                b.get("text", b.get("content", ""))[:60]
                for b in content
                if isinstance(b, dict)
            ]
            preview = " | ".join(texts)
        else:
            preview = str(content)[:120]
        summary_parts.append(f"[{role}]: {preview}")

    summary_text = (
        "[Earlier conversation summarized]\n" + "\n".join(summary_parts)
    )
    summary_msg: dict[str, Any] = {"role": "user", "content": summary_text}

    return [summary_msg] + list(recent)


# ── Public API ──────────────────────────────────────────────────────────────


def compact(
    messages: list[dict[str, Any]],
    keep_recent: int = 6,
) -> CompactionResult:
    """Compact a conversation by applying all three strategies in order.

    Args:
        messages: The conversation messages to compact.
        keep_recent: Number of recent messages to preserve verbatim.

    Returns:
        CompactionResult with compacted messages and token savings info.
    """
    original_tokens = _estimate_tokens(messages)

    # Deep copy to avoid mutating the original
    msgs = copy.deepcopy(messages)

    # Strategy 1: truncate long tool results
    msgs = _truncate_tool_results(msgs)

    # Strategy 2: deduplicate code blocks
    msgs = _dedup_code_blocks(msgs)

    # Strategy 3: summarize old turns
    msgs = _summarize_old_turns(msgs, keep_recent=keep_recent)

    compacted_tokens = _estimate_tokens(msgs)

    return CompactionResult(
        messages=msgs,
        original_tokens=original_tokens,
        compacted_tokens=compacted_tokens,
    )
