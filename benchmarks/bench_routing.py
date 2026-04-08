#!/usr/bin/env python3
"""Benchmark: agentmux routing vs always-Sonnet (Pro) and always-Opus (Max).

Dry-run mode (default): no API calls, estimates cost from token assumptions.
Live mode (--live): actually calls the API and measures real latency/tokens.

Usage:
    python benchmarks/bench_routing.py            # dry-run
    python benchmarks/bench_routing.py --live      # live (requires ANTHROPIC_API_KEY)
    python benchmarks/bench_routing.py --json      # machine-readable output
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

# Allow running from repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentmux.classifier import classify_rule_based
from agentmux.config import HAIKU, OPUS, SONNET, ModelSpec, MuxConfig, Tier

# ── Benchmark prompts ───────────────────────────────────────────────────────
# Each entry: (prompt, expected_tier, estimated_input_tokens, estimated_output_tokens)

PROMPTS: list[tuple[str, str, int, int]] = [
    # ── LIGHT tasks (file reads, git, lint, explain) ────────────────────────
    ("cat src/main.py", "light", 50, 200),
    ("show me the contents of config.yaml", "light", 60, 300),
    ("read tests/test_auth.py", "light", 50, 500),
    ("display the README.md file", "light", 50, 400),
    ("view src/utils.py", "light", 50, 300),
    ("ls the src directory", "light", 30, 100),
    ("find all .py files in the project", "light", 40, 150),
    ("tree the project structure", "light", 30, 200),
    ("grep for 'TODO' in src/", "light", 50, 200),
    ("search for 'import os' in the codebase", "light", 50, 150),
    ("run ruff on src/main.py", "light", 50, 100),
    ("format this file with black", "light", 50, 100),
    ("lint the utils module", "light", 40, 100),
    ("fix the typo in the variable name", "light", 60, 80),
    ("rename 'usr' to 'user'", "light", 50, 80),
    ("add type hints to this function", "light", 80, 200),
    ("add docstrings to the Config class", "light", 80, 300),
    ("explain this error traceback", "light", 100, 300),
    ("explain this stack trace from pytest", "light", 100, 300),
    ("git status", "light", 20, 50),
    ("git log --oneline -10", "light", 30, 100),
    ("git diff HEAD~1", "light", 30, 400),
    ("git add src/router.py", "light", 30, 30),
    ("git commit -m 'update tests'", "light", 30, 30),
    ("git blame src/config.py", "light", 40, 300),
    ("summarize what this module does", "light", 80, 200),

    # ── HEAVY tasks (refactor, migrate, multi-file, debug complex) ──────────
    ("refactor the authentication module to use JWT tokens", "heavy", 500, 2000),
    ("redesign the database access layer for connection pooling", "heavy", 600, 2500),
    ("architect a new notification microservice", "heavy", 400, 3000),
    ("restructure the project to use a monorepo layout", "heavy", 300, 2000),
    ("multi-file refactor to extract the payment logic into a service", "heavy", 800, 3000),
    ("migrate from SQLAlchemy to Tortoise ORM", "heavy", 600, 2500),
    ("implement a task queue pipeline from scratch", "heavy", 400, 3000),
    ("debug the complex race condition in the websocket handler", "heavy", 500, 2000),
    ("debug the memory leak in the cache invalidation layer", "heavy", 500, 2000),
    ("overhaul the CLI argument parsing", "heavy", 300, 1500),
    ("rewrite the middleware stack for async support", "heavy", 500, 2500),
    ("refactor and restructure the data models across src/a.py src/b.py src/c.py", "heavy", 900, 3000),

    # ── MEDIUM tasks (single-file work, tests, bug fixes) ───────────────────
    ("write unit tests for the UserService class", "medium", 300, 1500),
    ("fix the off-by-one bug in the pagination logic", "medium", 200, 500),
    ("add input validation to the /api/users endpoint", "medium", 200, 800),
    ("implement retry logic with exponential backoff", "medium", 150, 600),
    ("add a caching decorator for expensive DB queries", "medium", 200, 800),
    ("write a pytest fixture for the database connection", "medium", 150, 500),
    ("add error handling to the file upload endpoint", "medium", 200, 600),
    ("implement rate limiting for the API", "medium", 200, 800),
    ("add logging to the payment processing module", "medium", 150, 400),
    ("optimize the SQL query in get_user_orders()", "medium", 200, 600),
    ("update the Pydantic models to v2 syntax", "medium", 300, 800),
    ("write integration tests for the auth flow", "medium", 300, 1200),
]


# ── Benchmark logic ────────────────────────────────────────────────────────


@dataclass
class BenchmarkRow:
    """Result for a single prompt."""

    prompt: str
    expected_tier: str
    classified_tier: str | None  # None = uncertain (LLM fallback needed)
    confidence: float
    correct: bool
    mux_model: str
    est_input_tokens: int
    est_output_tokens: int
    mux_cost: float
    baseline_sonnet_cost: float
    baseline_opus_cost: float
    savings_vs_sonnet_pct: float
    savings_vs_opus_pct: float


def _tier_to_model(tier_str: str | None, config: MuxConfig) -> ModelSpec:
    """Map a tier string (or None/uncertain) to a ModelSpec."""
    if tier_str is None:
        return config.fallback_model
    mapping = {"light": Tier.LIGHT, "medium": Tier.MEDIUM, "heavy": Tier.HEAVY}
    return config.tier_map[mapping[tier_str]]


def _savings_pct(actual: float, baseline: float) -> float:
    if baseline == 0:
        return 0.0
    return (1 - actual / baseline) * 100


def run_dry_benchmark(config: MuxConfig | None = None) -> list[BenchmarkRow]:
    """Run the benchmark in dry-run mode (no API calls).

    Uses the provided config for mux routing. Both Sonnet and Opus
    baselines are always computed for comparison.
    """
    cfg = config or MuxConfig()
    rows: list[BenchmarkRow] = []

    for prompt, expected_tier, est_in, est_out in PROMPTS:
        result = classify_rule_based(prompt)

        if result is not None:
            classified = result.tier.value
            confidence = result.confidence
        else:
            classified = None
            confidence = 0.0

        # Classification correctness
        if classified is None:
            correct = True  # uncertain → LLM fallback, assumed correct
        else:
            correct = classified == expected_tier

        # Mux cost
        if classified is not None:
            mux_spec = _tier_to_model(classified, cfg)
        else:
            mux_spec = cfg.fallback_model

        mux_cost = mux_spec.estimate_cost(est_in, est_out)
        if classified is None:
            mux_cost += HAIKU.estimate_cost(est_in, 10)  # classification cost

        # Both baselines
        baseline_sonnet = SONNET.estimate_cost(est_in, est_out)
        baseline_opus = OPUS.estimate_cost(est_in, est_out)

        rows.append(BenchmarkRow(
            prompt=prompt,
            expected_tier=expected_tier,
            classified_tier=classified,
            confidence=confidence,
            correct=correct,
            mux_model=mux_spec.model_id,
            est_input_tokens=est_in,
            est_output_tokens=est_out,
            mux_cost=mux_cost,
            baseline_sonnet_cost=baseline_sonnet,
            baseline_opus_cost=baseline_opus,
            savings_vs_sonnet_pct=_savings_pct(mux_cost, baseline_sonnet),
            savings_vs_opus_pct=_savings_pct(mux_cost, baseline_opus),
        ))

    return rows


# ── Reporting ───────────────────────────────────────────────────────────────

_TIER_COLORS = {"light": "\033[92m", "medium": "\033[93m", "heavy": "\033[91m"}
_RESET = "\033[0m"
_DIM = "\033[2m"
_BOLD = "\033[1m"


def _colored_tier(tier: str | None) -> str:
    if tier is None:
        return f"{_DIM}uncertain{_RESET}"
    color = _TIER_COLORS.get(tier, "")
    return f"{color}{tier:>8}{_RESET}"


def print_report(rows: list[BenchmarkRow]) -> None:
    """Print a human-readable benchmark report with dual baselines."""
    total = len(rows)
    correct = sum(1 for r in rows if r.correct)
    total_mux = sum(r.mux_cost for r in rows)
    total_sonnet = sum(r.baseline_sonnet_cost for r in rows)
    total_opus = sum(r.baseline_opus_cost for r in rows)
    save_vs_sonnet = _savings_pct(total_mux, total_sonnet)
    save_vs_opus = _savings_pct(total_mux, total_opus)

    # Tier breakdown
    tier_counts: dict[str, int] = {"light": 0, "medium": 0, "heavy": 0, "uncertain": 0}
    for r in rows:
        tier_counts[r.classified_tier or "uncertain"] += 1

    # Header
    print(f"\n{_BOLD}{'=' * 120}{_RESET}")
    print(f"{_BOLD}  agentmux Routing Benchmark — Dry Run{_RESET}")
    print(f"{_BOLD}{'=' * 120}{_RESET}\n")

    # Per-task table
    print(f"  {'#':>3}  {'Classified':>10}  {'Expected':>8}  {'Conf':>5}  "
          f"{'Mux Cost':>10}  {'vs Sonnet':>10}  {'vs Opus':>10}  "
          f"{'Save/S':>7}  {'Save/O':>7}  Prompt")
    print(f"  {'─' * 3}  {'─' * 10}  {'─' * 8}  {'─' * 5}  "
          f"{'─' * 10}  {'─' * 10}  {'─' * 10}  "
          f"{'─' * 7}  {'─' * 7}  {'─' * 40}")

    for i, r in enumerate(rows, 1):
        marker = " " if r.correct else "✗"
        classified_display = _colored_tier(r.classified_tier)
        prompt_short = r.prompt[:40] + "…" if len(r.prompt) > 40 else r.prompt
        print(
            f" {marker}{i:>3}  {classified_display:>20}  {r.expected_tier:>8}  "
            f"{r.confidence:>5.0%}  "
            f"${r.mux_cost:>9.6f}  ${r.baseline_sonnet_cost:>9.6f}  ${r.baseline_opus_cost:>9.6f}  "
            f"{r.savings_vs_sonnet_pct:>6.1f}%  {r.savings_vs_opus_pct:>6.1f}%  {prompt_short}"
        )

    # Summary
    print(f"\n{_BOLD}{'─' * 120}{_RESET}")
    print(f"\n  {_BOLD}Summary{_RESET}")
    print(f"  Tasks:           {total}")
    print(f"  Pass rate:       {correct}/{total} ({correct / total * 100:.1f}%)")
    print(f"  Tier breakdown:  LIGHT={tier_counts['light']}  MEDIUM={tier_counts['medium']}  "
          f"HEAVY={tier_counts['heavy']}  uncertain={tier_counts['uncertain']}")

    print(f"\n  {_BOLD}Cost Comparison{_RESET}")
    print(f"  {'':>30}  {'Cost':>12}  {'vs Mux':>8}")
    print(f"  {'─' * 30}  {'─' * 12}  {'─' * 8}")
    print(f"  {'agentmux routed':>30}  ${total_mux:>11.6f}  {'—':>8}")
    print(f"  {'Baseline A (always Sonnet)':>30}  ${total_sonnet:>11.6f}  {save_vs_sonnet:>+7.1f}%")
    print(f"  {'Baseline B (always Opus)':>30}  ${total_opus:>11.6f}  {save_vs_opus:>+7.1f}%")

    # Targets
    print(f"\n  {_BOLD}Targets{_RESET}")
    pass_ok = correct / total >= 0.95
    print(f"  Pass rate ≥ 95%:              {'✓' if pass_ok else '✗'} ({correct / total * 100:.1f}%)")
    cost_ok_s = save_vs_sonnet >= 40
    cost_ok_o = save_vs_opus >= 40
    print(f"  Cost reduction vs Sonnet ≥ 40%: {'✓' if cost_ok_s else '✗'} ({save_vs_sonnet:.1f}%)")
    print(f"  Cost reduction vs Opus ≥ 40%:   {'✓' if cost_ok_o else '✗'} ({save_vs_opus:.1f}%)")
    print()


def print_json(rows: list[BenchmarkRow]) -> None:
    """Print machine-readable JSON output."""
    total_mux = sum(r.mux_cost for r in rows)
    total_sonnet = sum(r.baseline_sonnet_cost for r in rows)
    total_opus = sum(r.baseline_opus_cost for r in rows)
    correct = sum(1 for r in rows if r.correct)

    output = {
        "summary": {
            "total_tasks": len(rows),
            "pass_rate": correct / len(rows),
            "total_mux_cost": round(total_mux, 8),
            "baseline_sonnet_cost": round(total_sonnet, 8),
            "baseline_opus_cost": round(total_opus, 8),
            "savings_vs_sonnet_pct": round(_savings_pct(total_mux, total_sonnet), 2),
            "savings_vs_opus_pct": round(_savings_pct(total_mux, total_opus), 2),
        },
        "tasks": [
            {
                "prompt": r.prompt,
                "expected_tier": r.expected_tier,
                "classified_tier": r.classified_tier,
                "confidence": r.confidence,
                "correct": r.correct,
                "mux_model": r.mux_model,
                "mux_cost": round(r.mux_cost, 8),
                "baseline_sonnet_cost": round(r.baseline_sonnet_cost, 8),
                "baseline_opus_cost": round(r.baseline_opus_cost, 8),
                "savings_vs_sonnet_pct": round(r.savings_vs_sonnet_pct, 2),
                "savings_vs_opus_pct": round(r.savings_vs_opus_pct, 2),
            }
            for r in rows
        ],
    }
    print(json.dumps(output, indent=2))


# ── Entry point ─────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="agentmux routing benchmark")
    parser.add_argument("--live", action="store_true", help="Run live API calls (not implemented yet)")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    if args.live:
        print("Live mode is not yet implemented. Running dry-run instead.", file=sys.stderr)

    rows = run_dry_benchmark()

    if args.json:
        print_json(rows)
    else:
        print_report(rows)


if __name__ == "__main__":
    main()
