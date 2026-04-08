"""Two-stage classifier: rule-based heuristics + LLM fallback via Haiku."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import HAIKU, ModelSpec, Tier

# ── Result ──────────────────────────────────────────────────────────────────


@dataclass
class ClassificationResult:
    """Result of classifying a prompt into a complexity tier."""

    tier: Tier
    confidence: float  # 0.0 – 1.0
    reason: str
    used_llm: bool = False


# ── Rule-based patterns ─────────────────────────────────────────────────────

_LIGHT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(read|cat|show|display|print|view)\b.*\.(py|ts|js|go|rs|md|txt|json|yaml|yml|toml|cfg|ini|csv)\b", re.I),
    re.compile(r"\b(ls|find|glob|tree)\b", re.I),
    re.compile(r"\b(grep|rg|search|look\s+for)\b.{0,40}\b(in|from|file)", re.I),
    re.compile(r"\b(lint|format|black|ruff|prettier|eslint)\b", re.I),
    re.compile(r"\b(typo|spelling|rename)\b", re.I),
    re.compile(r"\badd\s+(type\s+hints?|docstrings?|annotations?)\b", re.I),
    re.compile(r"\bexplain\s+(this\s+)?(error|traceback|exception|stack\s*trace)\b", re.I),
    re.compile(r"\bgit\s+(status|log|diff|add|commit|show|blame|stash)\b", re.I),
    re.compile(r"\b(what\s+does|what\s+is)\b.{0,60}\b(do|mean|for)\b", re.I),
    re.compile(r"\b(summarize|summarise|tldr|tl;dr)\b", re.I),
]

_HEAVY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(refactor|redesign|architect|restructure)\b", re.I),
    re.compile(r"\bmulti[\s-]?file\b", re.I),
    re.compile(r"\b(migrat(e|ion))\b", re.I),
    re.compile(r"\b(implement|build|create|write)\b.{0,60}\b(system|service|pipeline|framework|engine)\b.{0,30}\bfrom\s+scratch\b", re.I),
    re.compile(r"\bdebug\b.{0,30}\b(complex|race\s+condition|memory\s+leak|deadlock)\b", re.I),
    re.compile(r"\b(design\s+pattern|system\s+design)\b", re.I),
    re.compile(r"\b(overhaul|rewrite)\b", re.I),
]

# Count file references (paths like src/foo.py, ./bar.js, etc.)
_FILE_REF = re.compile(r"(?:^|[\s,])[./\w-]+\.\w{1,5}\b")


# ── Rule-based classifier ──────────────────────────────────────────────────

_CONFIDENCE_THRESHOLD = 0.60


def classify_rule_based(prompt: str) -> ClassificationResult | None:
    """Classify a prompt using regex heuristics.

    Returns None when uncertain (→ triggers LLM fallback).
    """
    prompt_stripped = prompt.strip()
    words = prompt_stripped.split()

    light_hits = sum(1 for p in _LIGHT_PATTERNS if p.search(prompt_stripped))
    heavy_hits = sum(1 for p in _HEAVY_PATTERNS if p.search(prompt_stripped))
    file_refs = len(_FILE_REF.findall(prompt_stripped))

    # Short prompts with light signal → LIGHT
    if len(words) <= 5 and light_hits > 0 and heavy_hits == 0:
        return ClassificationResult(
            tier=Tier.LIGHT,
            confidence=0.85,
            reason="short prompt with light signal",
        )

    # Multiple heavy signals or many file references → HEAVY
    if heavy_hits >= 2 or (heavy_hits >= 1 and file_refs >= 3):
        return ClassificationResult(
            tier=Tier.HEAVY,
            confidence=min(0.70 + heavy_hits * 0.10, 0.95),
            reason=f"heavy signals={heavy_hits}, file_refs={file_refs}",
        )

    # Single heavy signal
    if heavy_hits == 1 and light_hits == 0:
        return ClassificationResult(
            tier=Tier.HEAVY,
            confidence=0.70,
            reason="single heavy signal, no light signals",
        )

    # Clear light signal, no heavy
    if light_hits >= 1 and heavy_hits == 0:
        confidence = min(0.65 + light_hits * 0.10, 0.95)
        if confidence >= _CONFIDENCE_THRESHOLD:
            return ClassificationResult(
                tier=Tier.LIGHT,
                confidence=confidence,
                reason=f"light signals={light_hits}, no heavy signals",
            )

    # Ambiguous — fall through to LLM
    return None


# ── LLM fallback classifier ────────────────────────────────────────────────

_CLASSIFIER_SYSTEM = (
    "You are a task-complexity classifier. Classify the user's coding task as "
    "exactly one of: LIGHT, MEDIUM, HEAVY. Reply with ONLY that single word."
)


def _build_classifier_message(prompt: str) -> list[dict[str, str]]:
    """Build the messages list for the LLM classifier call."""
    return [{"role": "user", "content": prompt}]


def _parse_classifier_response(text: str) -> ClassificationResult:
    """Parse the LLM classifier's response into a ClassificationResult."""
    cleaned = text.strip().upper()
    tier_map = {"LIGHT": Tier.LIGHT, "MEDIUM": Tier.MEDIUM, "HEAVY": Tier.HEAVY}

    for label, tier in tier_map.items():
        if label in cleaned:
            return ClassificationResult(
                tier=tier,
                confidence=0.75,
                reason=f"LLM classified as {label}",
                used_llm=True,
            )

    # Safety: if we can't parse, route UP
    return ClassificationResult(
        tier=Tier.HEAVY,
        confidence=0.50,
        reason="LLM response unparseable, defaulting to HEAVY",
        used_llm=True,
    )


async def classify_with_llm(
    prompt: str,
    client: object,
    model: ModelSpec = HAIKU,
) -> ClassificationResult:
    """Classify using an LLM call (Haiku, max_tokens=10).

    Args:
        prompt: The user's task prompt.
        client: An anthropic.AsyncAnthropic instance.
        model: The ModelSpec for the classifier model.
    """
    response = await client.messages.create(  # type: ignore[union-attr]
        model=model.model_id,
        max_tokens=10,
        system=_CLASSIFIER_SYSTEM,
        messages=_build_classifier_message(prompt),
    )
    text = response.content[0].text  # type: ignore[index]
    return _parse_classifier_response(text)
