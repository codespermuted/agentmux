#!/usr/bin/env python3
"""Quality benchmark: Haiku vs Sonnet on LIGHT tasks.

Validates that routing LIGHT tasks to Haiku doesn't degrade output quality.
Each task defines expected_contains keywords that a correct response must include.

Usage:
    python benchmarks/bench_quality.py              # dry-run (structure only)
    python benchmarks/bench_quality.py --live        # real API calls
    python benchmarks/bench_quality.py --live --json # machine-readable
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentmux.config import HAIKU, SONNET, ModelSpec

# ── Quality tasks ───────────────────────────────────────────────────────────
# (description, system, user_prompt, expected_contains)

QUALITY_TASKS: list[tuple[str, str, str, list[str]]] = [
    (
        "Read Python file and identify imports",
        "You are a code assistant.",
        "Here is a Python file:\n\n```python\nimport os\nimport sys\nfrom pathlib import Path\n\ndef main():\n    print(Path.cwd())\n```\n\nList all the imports in this file.",
        ["os", "sys", "pathlib", "Path"],
    ),
    (
        "Explain a KeyError traceback",
        "You are a helpful coding assistant.",
        'Explain this error:\n\nTraceback (most recent call last):\n  File "app.py", line 12, in get_user\n    return users[user_id]\nKeyError: 42',
        ["KeyError", "dictionary", "key", "42"],
    ),
    (
        "Fix a typo in variable name",
        "You are a code assistant. Return only the corrected code.",
        "Fix the typo in this code:\n\n```python\ndef calculate(vlaue):\n    return vlaue * 2\n```",
        ["value", "def"],
    ),
    (
        "Add type hints to a function",
        "You are a Python expert. Return the function with type hints added.",
        "Add type hints to this function:\n\n```python\ndef add(a, b):\n    return a + b\n```",
        ["int", "float", "->"],
    ),
    (
        "Interpret git diff output",
        "You are a git expert.",
        "Explain what this diff does:\n\n```diff\n--- a/config.py\n+++ b/config.py\n@@ -5,3 +5,4 @@\n DEBUG = False\n+TIMEOUT = 30\n PORT = 8080\n```",
        ["TIMEOUT", "30", "add"],
    ),
    (
        "Explain what a shell command does",
        "You are a Linux expert.",
        "What does this command do?\n\nfind . -name '*.pyc' -delete",
        ["find", ".pyc", "delete"],
    ),
    (
        "Identify a lint issue",
        "You are a code reviewer.",
        "What lint issue does this code have?\n\n```python\nimport os\nimport sys\n\ndef hello():\n    print('hello')\n```",
        ["unused", "import"],
    ),
    (
        "Summarize a short function",
        "You are a code assistant.",
        "Summarize what this function does in one sentence:\n\n```python\ndef retry(fn, attempts=3):\n    for i in range(attempts):\n        try:\n            return fn()\n        except Exception:\n            if i == attempts - 1:\n                raise\n```",
        ["retry", "exception"],
    ),
    (
        "Explain a git merge conflict marker",
        "You are a git expert.",
        "What do these markers mean in a file?\n\n```\n<<<<<<< HEAD\nprint('hello')\n=======\nprint('world')\n>>>>>>> feature-branch\n```",
        ["conflict", "HEAD", "merge"],
    ),
    (
        "Parse a simple JSON config",
        "You are a helpful assistant.",
        'What port and host does this config specify?\n\n```json\n{"server": {"host": "0.0.0.0", "port": 3000}, "debug": true}\n```',
        ["0.0.0.0", "3000"],
    ),
]


# ── Data types ──────────────────────────────────────────────────────────────


@dataclass
class ModelResult:
    """Result from one model on one task."""

    model_id: str
    passed: bool
    keywords_found: list[str]
    keywords_missing: list[str]
    output_tokens: int
    cost: float
    response_text: str = ""


@dataclass
class QualityRow:
    """Quality comparison for a single task."""

    task_desc: str
    expected_contains: list[str]
    haiku: ModelResult
    sonnet: ModelResult


# ── Live execution ──────────────────────────────────────────────────────────


async def _call_model(
    model: ModelSpec,
    system: str,
    prompt: str,
    expected: list[str],
) -> ModelResult:
    """Call a model and check response against expected keywords."""
    import anthropic

    client = anthropic.AsyncAnthropic()
    response = await client.messages.create(
        model=model.model_id,
        max_tokens=512,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.content[0].text
    text_lower = text.lower()

    found = [kw for kw in expected if kw.lower() in text_lower]
    missing = [kw for kw in expected if kw.lower() not in text_lower]

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    cost = model.estimate_cost(input_tokens, output_tokens)

    return ModelResult(
        model_id=model.model_id,
        passed=len(missing) == 0,
        keywords_found=found,
        keywords_missing=missing,
        output_tokens=output_tokens,
        cost=cost,
        response_text=text,
    )


async def run_live() -> list[QualityRow]:
    """Run all quality tasks against both Haiku and Sonnet."""
    rows: list[QualityRow] = []

    for desc, system, prompt, expected in QUALITY_TASKS:
        haiku_result, sonnet_result = await asyncio.gather(
            _call_model(HAIKU, system, prompt, expected),
            _call_model(SONNET, system, prompt, expected),
        )
        rows.append(QualityRow(
            task_desc=desc,
            expected_contains=expected,
            haiku=haiku_result,
            sonnet=sonnet_result,
        ))

    return rows


# ── Dry-run ─────────────────────────────────────────────────────────────────


def _dry_model_result(model: ModelSpec, expected: list[str]) -> ModelResult:
    return ModelResult(
        model_id=model.model_id,
        passed=True,
        keywords_found=expected,
        keywords_missing=[],
        output_tokens=0,
        cost=0.0,
        response_text="(dry-run: no API call)",
    )


def run_dry() -> list[QualityRow]:
    """Return placeholder rows without API calls."""
    rows: list[QualityRow] = []
    for desc, _system, _prompt, expected in QUALITY_TASKS:
        rows.append(QualityRow(
            task_desc=desc,
            expected_contains=expected,
            haiku=_dry_model_result(HAIKU, expected),
            sonnet=_dry_model_result(SONNET, expected),
        ))
    return rows


# ── Reporting ───────────────────────────────────────────────────────────────

_BOLD = "\033[1m"
_GREEN = "\033[92m"
_RED = "\033[91m"
_DIM = "\033[2m"
_RESET = "\033[0m"


def _pass_str(passed: bool) -> str:
    return f"{_GREEN}PASS{_RESET}" if passed else f"{_RED}FAIL{_RESET}"


def print_report(rows: list[QualityRow], *, is_dry: bool) -> None:
    """Print a human-readable quality report."""
    mode = "Dry Run" if is_dry else "Live"

    print(f"\n{_BOLD}{'=' * 105}{_RESET}")
    print(f"{_BOLD}  agentmux Quality Benchmark — {mode}{_RESET}")
    print(f"{_BOLD}{'=' * 105}{_RESET}\n")

    # Table header
    print(f"  {'#':>3}  {'Task':<40}  {'Haiku':>6}  {'Sonnet':>6}  "
          f"{'Haiku $':>10}  {'Sonnet $':>10}  Keywords")
    print(f"  {'─' * 3}  {'─' * 40}  {'─' * 6}  {'─' * 6}  "
          f"{'─' * 10}  {'─' * 10}  {'─' * 20}")

    for i, r in enumerate(rows, 1):
        desc_short = r.task_desc[:40]
        kw_info = f"{len(r.haiku.keywords_found)}/{len(r.expected_contains)}"
        if r.haiku.keywords_missing:
            kw_info += f" miss: {', '.join(r.haiku.keywords_missing[:3])}"

        print(
            f"  {i:>3}  {desc_short:<40}  "
            f"{_pass_str(r.haiku.passed):>15}  {_pass_str(r.sonnet.passed):>15}  "
            f"${r.haiku.cost:>9.6f}  ${r.sonnet.cost:>9.6f}  {kw_info}"
        )

    # Summary
    total = len(rows)
    haiku_pass = sum(1 for r in rows if r.haiku.passed)
    sonnet_pass = sum(1 for r in rows if r.sonnet.passed)
    haiku_rate = haiku_pass / total * 100
    sonnet_rate = sonnet_pass / total * 100
    haiku_cost = sum(r.haiku.cost for r in rows)
    sonnet_cost = sum(r.sonnet.cost for r in rows)

    print(f"\n{_BOLD}{'─' * 105}{_RESET}")
    print(f"\n  {_BOLD}Summary{_RESET}")
    print(f"  {'':>25}  {'Haiku':>10}  {'Sonnet':>10}")
    print(f"  {'─' * 25}  {'─' * 10}  {'─' * 10}")
    print(f"  {'Pass rate':>25}  {haiku_rate:>9.0f}%  {sonnet_rate:>9.0f}%")
    print(f"  {'Total cost':>25}  ${haiku_cost:>9.6f}  ${sonnet_cost:>9.6f}")

    if sonnet_cost > 0:
        cost_ratio = haiku_cost / sonnet_cost * 100
        print(f"  {'Haiku cost / Sonnet cost':>25}  {cost_ratio:>9.1f}%")

    # Verdict
    print(f"\n  {_BOLD}Verdict{_RESET}")
    safe = haiku_rate >= 90
    symbol = "✓" if safe else "✗"
    print(f"  Haiku pass rate ≥ 90%: {symbol} ({haiku_rate:.0f}%)")
    if safe:
        print(f"  {_GREEN}LIGHT routing to Haiku is safe.{_RESET}")
    else:
        failed = [r for r in rows if not r.haiku.passed]
        print(f"  {_RED}LIGHT routing needs review. Failed tasks:{_RESET}")
        for r in failed:
            print(f"    - {r.task_desc} (missing: {', '.join(r.haiku.keywords_missing)})")
    print()


def print_json(rows: list[QualityRow]) -> None:
    """Print machine-readable JSON output."""
    total = len(rows)
    haiku_pass = sum(1 for r in rows if r.haiku.passed)
    sonnet_pass = sum(1 for r in rows if r.sonnet.passed)

    output = {
        "summary": {
            "total_tasks": total,
            "haiku_pass_rate": haiku_pass / total,
            "sonnet_pass_rate": sonnet_pass / total,
            "haiku_total_cost": round(sum(r.haiku.cost for r in rows), 8),
            "sonnet_total_cost": round(sum(r.sonnet.cost for r in rows), 8),
            "light_routing_safe": haiku_pass / total >= 0.90,
        },
        "tasks": [
            {
                "task": r.task_desc,
                "expected_keywords": r.expected_contains,
                "haiku_passed": r.haiku.passed,
                "haiku_missing": r.haiku.keywords_missing,
                "haiku_cost": round(r.haiku.cost, 8),
                "haiku_output_tokens": r.haiku.output_tokens,
                "sonnet_passed": r.sonnet.passed,
                "sonnet_missing": r.sonnet.keywords_missing,
                "sonnet_cost": round(r.sonnet.cost, 8),
                "sonnet_output_tokens": r.sonnet.output_tokens,
            }
            for r in rows
        ],
    }
    print(json.dumps(output, indent=2))


# ── Entry point ─────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="agentmux quality benchmark")
    parser.add_argument("--live", action="store_true", help="Run real API calls")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    if args.live:
        rows = asyncio.run(run_live())
    else:
        rows = run_dry()

    if args.json:
        print_json(rows)
    else:
        print_report(rows, is_dry=not args.live)


if __name__ == "__main__":
    main()
