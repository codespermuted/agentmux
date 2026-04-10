"""Classifier accuracy tests — the most critical test suite."""

from __future__ import annotations

import pytest

from agentmux.classifier import ClassificationResult, classify_rule_based
from agentmux.config import Tier

# ── LIGHT tasks (15+ examples) ──────────────────────────────────────────────

LIGHT_CASES: list[tuple[str, str]] = [
    ("read src/main.py", "read file"),
    ("cat README.md", "cat file"),
    ("show me config.yaml", "show file"),
    ("ls the tests directory", "ls command"),
    ("find all .py files", "find files"),
    ("grep for 'TODO' in src/", "grep usage"),
    ("run ruff on this file", "lint/format"),
    ("format with black", "black formatter"),
    ("lint this file", "lint command"),
    ("fix the typo in variable name", "typo fix"),
    ("rename this variable", "rename"),
    ("add type hints to this function", "add type hints"),
    ("add docstrings to the class", "add docstrings"),
    ("explain this error traceback", "explain error"),
    ("explain this exception", "explain exception"),
    ("git status", "git status"),
    ("git log --oneline", "git log"),
    ("git diff HEAD~1", "git diff"),
    ("git add src/foo.py", "git add"),
    ("git commit -m 'fix typo'", "git commit"),
]


@pytest.mark.parametrize("prompt,desc", LIGHT_CASES, ids=[c[1] for c in LIGHT_CASES])
def test_light_classification(prompt: str, desc: str) -> None:
    result = classify_rule_based(prompt)
    assert result is not None, f"Expected LIGHT for '{desc}', got None (uncertain)"
    assert result.tier == Tier.LIGHT, f"Expected LIGHT for '{desc}', got {result.tier}"
    assert result.confidence >= 0.60


# ── HEAVY tasks (8+ examples) ───────────────────────────────────────────────

HEAVY_CASES: list[tuple[str, str]] = [
    ("refactor the authentication module", "refactor"),
    ("redesign the database layer", "redesign"),
    ("architect a new microservice", "architect"),
    ("restructure the project layout", "restructure"),
    ("multi-file refactor across the codebase", "multi-file"),
    ("migrate the database from Postgres to MySQL", "migration"),
    ("implement a payment pipeline from scratch", "from scratch"),
    ("debug the complex race condition in the worker pool", "debug race condition"),
    ("debug the memory leak in the cache layer", "debug memory leak"),
    ("overhaul the API layer", "overhaul"),
    ("rewrite the auth middleware", "rewrite"),
    (
        "refactor the data pipeline and restructure models across src/a.py src/b.py src/c.py",
        "multi-signal heavy",
    ),
]


@pytest.mark.parametrize("prompt,desc", HEAVY_CASES, ids=[c[1] for c in HEAVY_CASES])
def test_heavy_classification(prompt: str, desc: str) -> None:
    result = classify_rule_based(prompt)
    assert result is not None, f"Expected HEAVY for '{desc}', got None (uncertain)"
    assert result.tier == Tier.HEAVY, f"Expected HEAVY for '{desc}', got {result.tier}"
    assert result.confidence >= 0.60


# ── UNCERTAIN tasks (should return None → triggers LLM fallback) ────────────

UNCERTAIN_CASES: list[tuple[str, str]] = [
    ("help me with this code", "vague request"),
    ("can you improve the performance?", "ambiguous improvement"),
    ("what should I do next?", "open-ended question"),
    ("update the config", "ambiguous update"),
]


@pytest.mark.parametrize(
    "prompt,desc", UNCERTAIN_CASES, ids=[c[1] for c in UNCERTAIN_CASES]
)
def test_uncertain_classification(prompt: str, desc: str) -> None:
    result = classify_rule_based(prompt)
    assert result is None, f"Expected None (uncertain) for '{desc}', got {result}"


# ── MEDIUM tasks (rule-based should NOT return LIGHT; None is acceptable) ───
# By design, the rule-based classifier never directly emits MEDIUM — MEDIUM
# prompts fall through to the LLM fallback. The critical safety property is
# that they are never misclassified as LIGHT (which would route to Haiku and
# risk quality degradation on a task that needs Sonnet).

MEDIUM_CASES: list[tuple[str, str]] = [
    ("write unit tests for the UserService class", "write unit tests"),
    ("fix the bug where login fails on empty password", "fix specific bug"),
    ("add error handling to the payment processor", "add error handling"),
    ("implement a retry decorator with exponential backoff", "implement decorator"),
    ("review this pull request for issues", "code review"),
    ("convert this class-based view to a function-based view", "single-file refactor"),
    ("optimize this SQL query to avoid the N+1 problem", "query optimization"),
    ("write a function that parses ISO-8601 date strings", "write function"),
    ("fix the off-by-one error in the pagination logic", "fix off-by-one"),
    ("add input validation to the API endpoint", "add validation"),
]


@pytest.mark.parametrize("prompt,desc", MEDIUM_CASES, ids=[c[1] for c in MEDIUM_CASES])
def test_medium_not_classified_as_light(prompt: str, desc: str) -> None:
    """MEDIUM prompts must never be classified as LIGHT (safety > savings)."""
    result = classify_rule_based(prompt)
    if result is not None:
        assert result.tier != Tier.LIGHT, (
            f"False negative! MEDIUM task '{desc}' classified as LIGHT — "
            f"would route to Haiku and risk quality degradation."
        )


# ── Safety: no false negatives ──────────────────────────────────────────────


def test_no_heavy_classified_as_light() -> None:
    """Every known HEAVY task must never be classified as LIGHT."""
    for prompt, desc in HEAVY_CASES:
        result = classify_rule_based(prompt)
        if result is not None:
            assert result.tier != Tier.LIGHT, (
                f"False negative! '{desc}' classified as LIGHT"
            )


def test_no_medium_classified_as_light() -> None:
    """Every known MEDIUM task must never be classified as LIGHT."""
    for prompt, desc in MEDIUM_CASES:
        result = classify_rule_based(prompt)
        if result is not None:
            assert result.tier != Tier.LIGHT, (
                f"False negative! MEDIUM task '{desc}' classified as LIGHT"
            )


# ── ClassificationResult dataclass ──────────────────────────────────────────


def test_classification_result_fields() -> None:
    r = ClassificationResult(tier=Tier.MEDIUM, confidence=0.80, reason="test")
    assert r.tier == Tier.MEDIUM
    assert r.confidence == 0.80
    assert r.reason == "test"
    assert r.used_llm is False


def test_classification_result_llm_flag() -> None:
    r = ClassificationResult(tier=Tier.LIGHT, confidence=0.75, reason="llm", used_llm=True)
    assert r.used_llm is True
