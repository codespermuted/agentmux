"""Tests for bench_quality module."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bench_quality import (
    QUALITY_TASKS,
    ModelResult,
    QualityRow,
    run_dry,
)
from agentmux.config import HAIKU, SONNET, Tier


def test_quality_tasks_count() -> None:
    assert len(QUALITY_TASKS) >= 10


def test_quality_tasks_cover_all_tiers() -> None:
    tiers_present = {t[0] for t in QUALITY_TASKS}
    assert Tier.LIGHT in tiers_present
    assert Tier.MEDIUM in tiers_present
    assert Tier.HEAVY in tiers_present


def test_quality_tasks_have_expected_keywords() -> None:
    for tier, desc, system, prompt, expected in QUALITY_TASKS:
        assert isinstance(tier, Tier)
        assert len(expected) >= 2, f"Task '{desc}' needs at least 2 expected keywords"
        assert len(system) > 0
        assert len(prompt) > 0


def test_dry_run_returns_all_tasks() -> None:
    rows = run_dry()
    assert len(rows) == len(QUALITY_TASKS)


def test_dry_run_all_pass() -> None:
    rows = run_dry()
    for r in rows:
        assert r.haiku.passed is True
        assert r.sonnet.passed is True


def test_dry_run_zero_cost() -> None:
    rows = run_dry()
    for r in rows:
        assert r.haiku.cost == 0.0
        assert r.sonnet.cost == 0.0


def test_model_result_pass_logic() -> None:
    r = ModelResult(
        model_id="test",
        passed=True,
        keywords_found=["a", "b"],
        keywords_missing=[],
        output_tokens=10,
        cost=0.001,
    )
    assert r.passed is True

    r2 = ModelResult(
        model_id="test",
        passed=False,
        keywords_found=["a"],
        keywords_missing=["b"],
        output_tokens=10,
        cost=0.001,
    )
    assert r2.passed is False


def test_quality_row_structure() -> None:
    rows = run_dry()
    r = rows[0]
    assert isinstance(r.task_desc, str)
    assert isinstance(r.expected_contains, list)
    assert isinstance(r.haiku, ModelResult)
    assert isinstance(r.sonnet, ModelResult)
    assert r.haiku.model_id == HAIKU.model_id
    assert r.sonnet.model_id == SONNET.model_id


def test_dry_run_keywords_found_matches_expected() -> None:
    rows = run_dry()
    for r in rows:
        assert r.haiku.keywords_found == r.expected_contains
        assert r.haiku.keywords_missing == []
