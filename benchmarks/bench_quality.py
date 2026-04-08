#!/usr/bin/env python3
"""Quality benchmark: Haiku vs Sonnet vs Opus on LIGHT tasks.

Validates that routing LIGHT tasks to cheaper models doesn't degrade output quality.
Each task defines expected_contains keywords that a correct response must include.

Usage:
    python benchmarks/bench_quality.py                  # dry-run (structure only)
    python benchmarks/bench_quality.py --live            # real API calls (all 3 models)
    python benchmarks/bench_quality.py --live --skip-opus # skip Opus
    python benchmarks/bench_quality.py --live --haiku-only # Haiku only
    python benchmarks/bench_quality.py --live --json      # machine-readable
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentmux.config import HAIKU, SONNET, OPUS, ModelSpec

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
        ["int", "->"],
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
        ["retry|reattempt|tries again", "exception|error"],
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

_SKIP_RESULT_SENTINEL = "(skipped)"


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
    skipped: bool = False


@dataclass
class QualityRow:
    """Quality comparison for a single task across all models."""

    task_desc: str
    expected_contains: list[str]
    haiku: ModelResult
    sonnet: ModelResult | None = None
    opus: ModelResult | None = None


# ── Live execution ──────────────────────────────────────────────────────────

_BOLD = "\033[1m"
_GREEN = "\033[92m"
_RED = "\033[91m"
_YELLOW = "\033[93m"
_DIM = "\033[2m"
_RESET = "\033[0m"

_DELAY_BETWEEN_CALLS = 3  # seconds between API calls
_RETRY_DELAY = 10  # seconds to wait on 429/529 before single retry


def _skip_result(model: ModelSpec) -> ModelResult:
    """Return a SKIP result for a model that failed after retry."""
    return ModelResult(
        model_id=model.model_id,
        passed=False,
        keywords_found=[],
        keywords_missing=[],
        output_tokens=0,
        cost=0.0,
        response_text=_SKIP_RESULT_SENTINEL,
        skipped=True,
    )


async def _call_model(
    model: ModelSpec,
    system: str,
    prompt: str,
    expected: list[str],
    task_idx: int,
    total_calls: int,
    task_desc: str,
) -> ModelResult:
    """Call a model and check response against expected keywords."""
    import anthropic

    label = model.model_id.split("-")[1].capitalize()  # Haiku/Sonnet/Opus
    prefix = f"  [{task_idx}/{total_calls}] {label:<6} - {task_desc[:45]:<45}"

    client = anthropic.AsyncAnthropic()
    for attempt in range(2):  # 1 try + 1 retry
        try:
            response = await client.messages.create(
                model=model.model_id,
                max_tokens=512,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            break
        except anthropic.APIStatusError as e:
            if e.status_code in (429, 529) and attempt == 0:
                print(f"{prefix} {_YELLOW}RETRY{_RESET} ({e.status_code}, wait {_RETRY_DELAY}s)", flush=True)
                await asyncio.sleep(_RETRY_DELAY)
                continue
            # Second attempt failed or non-retryable error
            print(f"{prefix} {_YELLOW}SKIP{_RESET} ({e.status_code})", flush=True)
            return _skip_result(model)

    text = response.content[0].text
    text_lower = text.lower()

    def _kw_match(kw: str, text: str) -> bool:
        """Match keyword with | synonym support."""
        return any(alt.strip().lower() in text for alt in kw.split("|"))

    found = [kw for kw in expected if _kw_match(kw, text_lower)]
    missing = [kw for kw in expected if not _kw_match(kw, text_lower)]

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    cost = model.estimate_cost(input_tokens, output_tokens)
    passed = len(missing) == 0

    status = f"{_GREEN}PASS{_RESET}" if passed else f"{_RED}FAIL{_RESET} (miss: {', '.join(missing[:3])})"
    print(f"{prefix} {status}", flush=True)

    return ModelResult(
        model_id=model.model_id,
        passed=passed,
        keywords_found=found,
        keywords_missing=missing,
        output_tokens=output_tokens,
        cost=cost,
        response_text=text,
    )


async def run_live(
    *,
    skip_sonnet: bool = False,
    skip_opus: bool = False,
) -> list[QualityRow]:
    """Run all quality tasks against selected models sequentially."""
    models_to_run: list[tuple[str, ModelSpec]] = [("haiku", HAIKU)]
    if not skip_sonnet:
        models_to_run.append(("sonnet", SONNET))
    if not skip_opus:
        models_to_run.append(("opus", OPUS))

    total_calls = len(QUALITY_TASKS) * len(models_to_run)
    call_idx = 0
    rows: list[QualityRow] = []

    print(f"\n{_BOLD}  Running {total_calls} API calls ({len(QUALITY_TASKS)} tasks x {len(models_to_run)} models)...{_RESET}\n", flush=True)

    for desc, system, prompt, expected in QUALITY_TASKS:
        results: dict[str, ModelResult] = {}
        for name, model in models_to_run:
            call_idx += 1
            result = await _call_model(model, system, prompt, expected, call_idx, total_calls, desc)
            results[name] = result
            if call_idx < total_calls:
                await asyncio.sleep(_DELAY_BETWEEN_CALLS)

        rows.append(QualityRow(
            task_desc=desc,
            expected_contains=expected,
            haiku=results["haiku"],
            sonnet=results.get("sonnet"),
            opus=results.get("opus"),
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


def run_dry(*, skip_sonnet: bool = False, skip_opus: bool = False) -> list[QualityRow]:
    """Return placeholder rows without API calls."""
    rows: list[QualityRow] = []
    for desc, _system, _prompt, expected in QUALITY_TASKS:
        rows.append(QualityRow(
            task_desc=desc,
            expected_contains=expected,
            haiku=_dry_model_result(HAIKU, expected),
            sonnet=None if skip_sonnet else _dry_model_result(SONNET, expected),
            opus=None if skip_opus else _dry_model_result(OPUS, expected),
        ))
    return rows


# ── Reporting ───────────────────────────────────────────────────────────────


def _status_str(result: ModelResult | None) -> str:
    if result is None:
        return f"{_DIM} --  {_RESET}"
    if result.skipped:
        return f"{_YELLOW}SKIP{_RESET}"
    return f"{_GREEN}PASS{_RESET}" if result.passed else f"{_RED}FAIL{_RESET}"


def _cost_str(result: ModelResult | None) -> str:
    if result is None:
        return f"{'--':>10}"
    return f"${result.cost:>9.6f}"


def print_report(rows: list[QualityRow], *, is_dry: bool) -> None:
    """Print a human-readable quality report."""
    mode = "Dry Run" if is_dry else "Live"
    has_sonnet = any(r.sonnet is not None for r in rows)
    has_opus = any(r.opus is not None for r in rows)

    print(f"\n{_BOLD}{'=' * 120}{_RESET}")
    print(f"{_BOLD}  agentmux Quality Benchmark — {mode}{_RESET}")
    print(f"{_BOLD}{'=' * 120}{_RESET}\n")

    # Table header
    hdr = f"  {'#':>3}  {'Task':<40}  {'Haiku':>6}"
    sep = f"  {'─' * 3}  {'─' * 40}  {'─' * 6}"
    cost_hdr = f"  {'Haiku $':>10}"
    cost_sep = f"  {'─' * 10}"
    if has_sonnet:
        hdr += f"  {'Sonnet':>6}"
        sep += f"  {'─' * 6}"
        cost_hdr += f"  {'Sonnet $':>10}"
        cost_sep += f"  {'─' * 10}"
    if has_opus:
        hdr += f"  {'Opus':>6}"
        sep += f"  {'─' * 6}"
        cost_hdr += f"  {'Opus $':>10}"
        cost_sep += f"  {'─' * 10}"
    print(hdr + cost_hdr + "  Keywords")
    print(sep + cost_sep + f"  {'─' * 20}")

    for i, r in enumerate(rows, 1):
        desc_short = r.task_desc[:40]
        kw_info = f"{len(r.haiku.keywords_found)}/{len(r.expected_contains)}"
        if r.haiku.keywords_missing and not r.haiku.skipped:
            kw_info += f" miss: {', '.join(r.haiku.keywords_missing[:3])}"

        line = f"  {i:>3}  {desc_short:<40}  {_status_str(r.haiku):>15}"
        if has_sonnet:
            line += f"  {_status_str(r.sonnet):>15}"
        if has_opus:
            line += f"  {_status_str(r.opus):>15}"
        line += f"  {_cost_str(r.haiku)}"
        if has_sonnet:
            line += f"  {_cost_str(r.sonnet)}"
        if has_opus:
            line += f"  {_cost_str(r.opus)}"
        line += f"  {kw_info}"
        print(line)

    # Summary
    print(f"\n{_BOLD}{'─' * 120}{_RESET}")
    print(f"\n  {_BOLD}Summary{_RESET}")

    models: list[tuple[str, list[ModelResult | None]]] = [
        ("Haiku", [r.haiku for r in rows]),
    ]
    if has_sonnet:
        models.append(("Sonnet", [r.sonnet for r in rows]))
    if has_opus:
        models.append(("Opus", [r.opus for r in rows]))

    hdr_line = f"  {'':>25}"
    sep_line = f"  {'─' * 25}"
    for name, _ in models:
        hdr_line += f"  {name:>10}"
        sep_line += f"  {'─' * 10}"
    print(hdr_line)
    print(sep_line)

    # Pass rate (excluding skips)
    rate_line = f"  {'Pass rate':>25}"
    for _, results in models:
        evaluated = [r for r in results if r is not None and not r.skipped]
        if evaluated:
            rate = sum(1 for r in evaluated if r.passed) / len(evaluated) * 100
            rate_line += f"  {rate:>9.0f}%"
        else:
            rate_line += f"  {'--':>10}"
    print(rate_line)

    # Skipped count
    skip_line = f"  {'Skipped':>25}"
    any_skips = False
    for _, results in models:
        skipped = sum(1 for r in results if r is not None and r.skipped)
        if skipped > 0:
            any_skips = True
        skip_line += f"  {skipped:>10}"
    if any_skips:
        print(skip_line)

    # Total cost
    cost_line = f"  {'Total cost':>25}"
    for _, results in models:
        total_cost = sum(r.cost for r in results if r is not None)
        cost_line += f"  ${total_cost:>9.6f}"
    print(cost_line)

    # Verdict
    haiku_results = [r.haiku for r in rows]
    haiku_evaluated = [r for r in haiku_results if not r.skipped]
    if haiku_evaluated:
        haiku_rate = sum(1 for r in haiku_evaluated if r.passed) / len(haiku_evaluated) * 100
    else:
        haiku_rate = 0.0

    print(f"\n  {_BOLD}Verdict{_RESET}")
    safe = haiku_rate >= 90
    symbol = "✓" if safe else "✗"
    print(f"  Haiku pass rate >= 90%: {symbol} ({haiku_rate:.0f}%)")
    if safe:
        print(f"  {_GREEN}LIGHT routing to Haiku is safe.{_RESET}")
    else:
        failed = [r for r in rows if not r.haiku.passed and not r.haiku.skipped]
        print(f"  {_RED}LIGHT routing needs review. Failed tasks:{_RESET}")
        for r in failed:
            print(f"    - {r.task_desc} (missing: {', '.join(r.haiku.keywords_missing)})")
    print()


def print_json(rows: list[QualityRow]) -> None:
    """Print machine-readable JSON output."""
    def _model_summary(results: list[ModelResult | None]) -> dict:
        evaluated = [r for r in results if r is not None and not r.skipped]
        skipped = sum(1 for r in results if r is not None and r.skipped)
        return {
            "pass_rate": sum(1 for r in evaluated if r.passed) / len(evaluated) if evaluated else None,
            "total_cost": round(sum(r.cost for r in results if r is not None), 8),
            "skipped": skipped,
        }

    def _model_task(r: ModelResult | None) -> dict | None:
        if r is None:
            return None
        return {
            "passed": r.passed,
            "skipped": r.skipped,
            "missing": r.keywords_missing,
            "cost": round(r.cost, 8),
            "output_tokens": r.output_tokens,
        }

    output = {
        "summary": {
            "total_tasks": len(rows),
            "haiku": _model_summary([r.haiku for r in rows]),
            "sonnet": _model_summary([r.sonnet for r in rows]),
            "opus": _model_summary([r.opus for r in rows]),
        },
        "tasks": [
            {
                "task": r.task_desc,
                "expected_keywords": r.expected_contains,
                "haiku": _model_task(r.haiku),
                "sonnet": _model_task(r.sonnet),
                "opus": _model_task(r.opus),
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
    parser.add_argument("--haiku-only", action="store_true", help="Only run Haiku")
    parser.add_argument("--skip-sonnet", action="store_true", help="Skip Sonnet")
    parser.add_argument("--skip-opus", action="store_true", help="Skip Opus")
    args = parser.parse_args()

    skip_sonnet = args.skip_sonnet or args.haiku_only
    skip_opus = args.skip_opus or args.haiku_only

    if args.live:
        rows = asyncio.run(run_live(skip_sonnet=skip_sonnet, skip_opus=skip_opus))
    else:
        rows = run_dry(skip_sonnet=skip_sonnet, skip_opus=skip_opus)

    if args.json:
        print_json(rows)
    else:
        print_report(rows, is_dry=not args.live)


if __name__ == "__main__":
    main()
