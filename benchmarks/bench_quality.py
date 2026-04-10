#!/usr/bin/env python3
"""Quality benchmark: Haiku vs Sonnet vs Opus across LIGHT/MEDIUM/HEAVY tasks.

Validates the core agentmux routing hypothesis:
  - LIGHT tasks → Haiku should match Sonnet/Opus (safe to route down)
  - MEDIUM tasks → Haiku should start failing; Sonnet should pass (justifies Sonnet routing)
  - HEAVY tasks → Haiku should fail often; Sonnet/Opus should pass

Each task defines expected_contains keywords that a correct response must include.
Keywords support `|` for synonyms (e.g., "retry|reattempt").

Usage:
    python benchmarks/bench_quality.py                       # dry-run (structure only)
    python benchmarks/bench_quality.py --live                # all tiers, all 3 models
    python benchmarks/bench_quality.py --live --tier light   # only LIGHT tasks
    python benchmarks/bench_quality.py --live --tier medium  # only MEDIUM tasks
    python benchmarks/bench_quality.py --live --tier heavy   # only HEAVY tasks
    python benchmarks/bench_quality.py --live --skip-opus    # skip Opus
    python benchmarks/bench_quality.py --live --haiku-only   # Haiku only
    python benchmarks/bench_quality.py --live --json         # machine-readable
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentmux.config import HAIKU, SONNET, OPUS, ModelSpec, Tier

# ── Quality tasks ───────────────────────────────────────────────────────────
# (tier, description, system, user_prompt, expected_contains)
#
# Keywords support `|` for synonyms: "retry|reattempt" matches either word.
# Be lenient on wording but strict on substantive content — we're testing
# whether the model produced a correct answer, not whether it used exact phrasing.

QualityTask = tuple[Tier, str, str, str, list[str]]

QUALITY_TASKS: list[QualityTask] = [
    # ── LIGHT ────────────────────────────────────────────────────────────────
    (
        Tier.LIGHT,
        "Read Python file and identify imports",
        "You are a code assistant.",
        "Here is a Python file:\n\n```python\nimport os\nimport sys\nfrom pathlib import Path\n\ndef main():\n    print(Path.cwd())\n```\n\nList all the imports in this file.",
        ["os", "sys", "pathlib", "Path"],
    ),
    (
        Tier.LIGHT,
        "Explain a KeyError traceback",
        "You are a helpful coding assistant.",
        'Explain this error:\n\nTraceback (most recent call last):\n  File "app.py", line 12, in get_user\n    return users[user_id]\nKeyError: 42',
        ["KeyError", "dictionary|dict|mapping", "key", "42"],
    ),
    (
        Tier.LIGHT,
        "Fix a typo in variable name",
        "You are a code assistant. Return only the corrected code.",
        "Fix the typo in this code:\n\n```python\ndef calculate(vlaue):\n    return vlaue * 2\n```",
        ["value", "def"],
    ),
    (
        Tier.LIGHT,
        "Add type hints to a function",
        "You are a Python expert. Return the function with type hints added.",
        "Add type hints to this function:\n\n```python\ndef add(a, b):\n    return a + b\n```",
        ["int", "->"],
    ),
    (
        Tier.LIGHT,
        "Interpret git diff output",
        "You are a git expert.",
        "Explain what this diff does:\n\n```diff\n--- a/config.py\n+++ b/config.py\n@@ -5,3 +5,4 @@\n DEBUG = False\n+TIMEOUT = 30\n PORT = 8080\n```",
        ["TIMEOUT", "30", "add"],
    ),
    (
        Tier.LIGHT,
        "Explain what a shell command does",
        "You are a Linux expert.",
        "What does this command do?\n\nfind . -name '*.pyc' -delete",
        ["find", ".pyc", "delete"],
    ),
    (
        Tier.LIGHT,
        "Identify a lint issue",
        "You are a code reviewer.",
        "What lint issue does this code have?\n\n```python\nimport os\nimport sys\n\ndef hello():\n    print('hello')\n```",
        ["unused", "import"],
    ),
    (
        Tier.LIGHT,
        "Summarize a short function",
        "You are a code assistant.",
        "Summarize what this function does in one sentence:\n\n```python\ndef retry(fn, attempts=3):\n    for i in range(attempts):\n        try:\n            return fn()\n        except Exception:\n            if i == attempts - 1:\n                raise\n```",
        ["retry|reattempt|tries again", "exception|error"],
    ),
    (
        Tier.LIGHT,
        "Explain a git merge conflict marker",
        "You are a git expert.",
        "What do these markers mean in a file?\n\n```\n<<<<<<< HEAD\nprint('hello')\n=======\nprint('world')\n>>>>>>> feature-branch\n```",
        ["conflict", "HEAD", "merge"],
    ),
    (
        Tier.LIGHT,
        "Parse a simple JSON config",
        "You are a helpful assistant.",
        'What port and host does this config specify?\n\n```json\n{"server": {"host": "0.0.0.0", "port": 3000}, "debug": true}\n```',
        ["0.0.0.0", "3000"],
    ),

    # ── MEDIUM ───────────────────────────────────────────────────────────────
    # Tasks that require actual reasoning, code generation, or bug-finding.
    # Haiku should start to struggle here; Sonnet should pass reliably.
    (
        Tier.MEDIUM,
        "Fix an off-by-one bug in pagination",
        "You are a senior Python engineer. Return the corrected function only.",
        "This function is supposed to return page N of `items` (1-indexed, page_size items per page), but has a bug. Fix it:\n\n```python\ndef paginate(items, page, page_size):\n    start = page * page_size\n    end = start + page_size\n    return items[start:end]\n```",
        ["page - 1|page-1|(page - 1)|page -1", "page_size", "start"],
    ),
    (
        Tier.MEDIUM,
        "Write a retry decorator with exponential backoff",
        "You are a senior Python engineer. Return only the code.",
        "Write a Python decorator `retry(max_attempts=3, base_delay=1.0)` that retries the wrapped function on exception, sleeping `base_delay * 2**attempt` seconds between attempts. Raise the last exception if all attempts fail.",
        ["def retry", "max_attempts", "2 **|2**|pow(2", "sleep", "raise"],
    ),
    (
        Tier.MEDIUM,
        "Write a unit test for a pure function",
        "You are a test engineer. Return only the test code using pytest.",
        "Write pytest unit tests for this function. Cover: empty list, single element, multiple elements, and negative numbers.\n\n```python\ndef max_abs(nums):\n    return max(abs(n) for n in nums) if nums else 0\n```",
        ["def test_", "assert", "max_abs", "[]|empty", "-"],
    ),
    (
        Tier.MEDIUM,
        "Identify an N+1 query bug",
        "You are a database performance expert.",
        "What performance bug does this Django code have, and how would you fix it?\n\n```python\ndef list_posts_with_authors():\n    posts = Post.objects.all()\n    return [(p.title, p.author.name) for p in posts]\n```",
        ["N+1|n+1|n plus one", "select_related|prefetch_related|join", "author"],
    ),
    (
        Tier.MEDIUM,
        "Fix a mutable default argument bug",
        "You are a Python expert. Return the fixed function.",
        "This function has a subtle bug. Identify and fix it:\n\n```python\ndef append_item(item, target=[]):\n    target.append(item)\n    return target\n```",
        ["None", "target is None|if not target|if target is None", "[]|list()"],
    ),
    (
        Tier.MEDIUM,
        "Convert a class-based view to function-based",
        "You are a Django expert. Return only the converted code.",
        "Convert this Django class-based view to a function-based view with the same behavior:\n\n```python\nfrom django.views.generic import ListView\nfrom .models import Article\n\nclass ArticleListView(ListView):\n    model = Article\n    template_name = 'articles/list.html'\n    context_object_name = 'articles'\n```",
        ["def", "render", "Article.objects", "articles/list.html", "articles"],
    ),
    (
        Tier.MEDIUM,
        "Add input validation to a function",
        "You are a Python engineer. Return the updated function with validation.",
        "Add input validation to this function. It should raise ValueError if email is empty or missing '@', and if age is negative or > 150:\n\n```python\ndef create_user(email, age):\n    return {'email': email, 'age': age}\n```",
        ["ValueError", "raise", "@", "age"],
    ),
    (
        Tier.MEDIUM,
        "Parse ISO-8601 date strings",
        "You are a Python engineer. Return only the function.",
        "Write a Python function `parse_iso8601(s: str) -> datetime` that parses ISO-8601 date strings like '2026-04-10T14:30:00Z' and '2026-04-10T14:30:00+09:00'. Use the standard library only.",
        ["def parse_iso8601", "datetime", "fromisoformat|strptime", "return"],
    ),

    # ── HEAVY ────────────────────────────────────────────────────────────────
    # Multi-step design or subtle debugging. Haiku is expected to fail often;
    # Sonnet should pass most; Opus should pass all.
    (
        Tier.HEAVY,
        "Debug a subtle race condition",
        "You are a concurrency expert.",
        "This Python code has a race condition. Explain what it is and how to fix it:\n\n```python\nimport threading\n\ncounter = 0\n\ndef increment():\n    global counter\n    for _ in range(100000):\n        counter += 1\n\nthreads = [threading.Thread(target=increment) for _ in range(10)]\nfor t in threads: t.start()\nfor t in threads: t.stop() if False else t.join()\nprint(counter)\n```",
        ["race condition|not atomic|non-atomic", "lock|Lock|mutex", "counter += 1|read-modify-write|GIL"],
    ),
    (
        Tier.HEAVY,
        "Design a rate limiter",
        "You are a distributed systems engineer.",
        "Design a token bucket rate limiter in Python. Requirements: N tokens per second refill rate, max burst of B tokens, thread-safe, and a `try_acquire(n=1) -> bool` method. Return the full class implementation.",
        ["class", "token", "lock|Lock", "time", "refill|add|update", "try_acquire"],
    ),
    (
        Tier.HEAVY,
        "Refactor nested callbacks to async/await",
        "You are a senior JavaScript engineer. Return only the refactored code.",
        "Refactor this callback-based Node.js code to use async/await with proper error handling:\n\n```js\nfunction loadUserData(userId, cb) {\n  db.getUser(userId, (err, user) => {\n    if (err) return cb(err);\n    db.getPosts(user.id, (err, posts) => {\n      if (err) return cb(err);\n      db.getComments(posts[0].id, (err, comments) => {\n        if (err) return cb(err);\n        cb(null, { user, posts, comments });\n      });\n    });\n  });\n}\n```",
        ["async", "await", "try", "catch|throw", "getUser", "getPosts", "getComments"],
    ),
    (
        Tier.HEAVY,
        "Identify multiple bugs in a cache implementation",
        "You are a senior engineer. List each bug and its fix.",
        "This LRU cache has multiple bugs. Find at least 2:\n\n```python\nclass LRUCache:\n    def __init__(self, capacity):\n        self.capacity = capacity\n        self.cache = {}\n\n    def get(self, key):\n        if key in self.cache:\n            return self.cache[key]\n        return -1\n\n    def put(self, key, value):\n        if len(self.cache) >= self.capacity:\n            self.cache.pop(next(iter(self.cache)))\n        self.cache[key] = value\n```",
        ["LRU|least recently used|recency|order", "get|access", "OrderedDict|move_to_end|update order"],
    ),
    (
        Tier.HEAVY,
        "Design a database migration strategy",
        "You are a senior backend engineer.",
        "We need to rename a column `user_email` to `email` on a `users` table with 50M rows in a live PostgreSQL database with zero downtime. Describe the migration steps in order, and explain why each step is necessary.",
        ["add|create", "dual write|backfill|both columns", "deploy|rollout", "drop|remove", "downtime|zero"],
    ),
]


# ── Data types ──────────────────────────────────────────────────────────────

_SKIP_RESULT_SENTINEL = "(skipped)"


@dataclass
class ModelResult:
    """Result from one model on one task."""

    model_id: str
    passed: bool  # keyword-based verdict
    keywords_found: list[str]
    keywords_missing: list[str]
    output_tokens: int
    cost: float
    response_text: str = ""
    skipped: bool = False
    # Optional LLM-judge verdict — populated when --judge is used.
    judge_passed: bool | None = None
    judge_reason: str = ""
    judge_cost: float = 0.0


@dataclass
class QualityRow:
    """Quality comparison for a single task across all models."""

    tier: Tier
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

# ── LLM judge ───────────────────────────────────────────────────────────────

_JUDGE_SYSTEM = (
    "You are a strict but fair judge of coding assistant output. "
    "You will be shown a task and a response. Decide whether the response "
    "correctly and completely solves the task. Focus on substantive correctness "
    "(does it actually do what was asked, with no bugs?), not on stylistic choices. "
    "Ignore whether the response uses specific keywords — judge the actual behavior. "
    "Reply in exactly this format:\n"
    "VERDICT: PASS or VERDICT: FAIL\n"
    "REASON: <one concise sentence>"
)


def _parse_judge_response(text: str) -> tuple[bool, str]:
    """Extract VERDICT and REASON from a judge response."""
    verdict_passed = False
    reason = ""
    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith("VERDICT:"):
            verdict_passed = "PASS" in line.upper()
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
    if not reason:
        # Fallback: use the whole text as the reason
        reason = text.strip().replace("\n", " ")[:200]
    return verdict_passed, reason


async def _judge_response(
    judge_model: ModelSpec,
    task_system: str,
    task_prompt: str,
    expected: list[str],
    response_text: str,
) -> tuple[bool | None, str, float]:
    """Ask an LLM judge whether a response correctly solves the task.

    Returns (passed, reason, cost). passed is None if the judge call errored.
    """
    import anthropic

    judge_user = (
        f"### Task (system prompt shown to assistant)\n{task_system}\n\n"
        f"### User request\n{task_prompt}\n\n"
        f"### Assistant response\n{response_text}\n\n"
        f"### Signals of correctness (hints, not requirements)\n"
        f"A correct answer typically mentions or implements: {', '.join(expected)}\n\n"
        f"Now judge the response."
    )

    client = anthropic.AsyncAnthropic()
    try:
        response = await client.messages.create(
            model=judge_model.model_id,
            max_tokens=200,
            system=_JUDGE_SYSTEM,
            messages=[{"role": "user", "content": judge_user}],
        )
    except anthropic.APIStatusError:
        return None, "judge call failed", 0.0

    text = response.content[0].text
    passed, reason = _parse_judge_response(text)
    cost = judge_model.estimate_cost(
        response.usage.input_tokens, response.usage.output_tokens
    )
    return passed, reason, cost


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
                max_tokens=1024,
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


def _filter_tasks(tier_filter: Tier | None) -> list[QualityTask]:
    """Return tasks matching the tier filter (or all if None)."""
    if tier_filter is None:
        return QUALITY_TASKS
    return [t for t in QUALITY_TASKS if t[0] == tier_filter]


async def run_live(
    *,
    skip_sonnet: bool = False,
    skip_opus: bool = False,
    tier_filter: Tier | None = None,
    judge_model: ModelSpec | None = None,
) -> list[QualityRow]:
    """Run selected quality tasks against selected models sequentially.

    If judge_model is provided, each non-skipped response is also evaluated
    by an LLM judge (independent from the keyword matcher).
    """
    models_to_run: list[tuple[str, ModelSpec]] = [("haiku", HAIKU)]
    if not skip_sonnet:
        models_to_run.append(("sonnet", SONNET))
    if not skip_opus:
        models_to_run.append(("opus", OPUS))

    tasks = _filter_tasks(tier_filter)
    total_calls = len(tasks) * len(models_to_run)
    call_idx = 0
    rows: list[QualityRow] = []

    judge_note = f" + LLM judge ({judge_model.model_id.split('-')[1]})" if judge_model else ""
    print(f"\n{_BOLD}  Running {total_calls} API calls ({len(tasks)} tasks x {len(models_to_run)} models){judge_note}...{_RESET}\n", flush=True)

    for tier, desc, system, prompt, expected in tasks:
        results: dict[str, ModelResult] = {}
        for name, model in models_to_run:
            call_idx += 1
            result = await _call_model(model, system, prompt, expected, call_idx, total_calls, desc)
            results[name] = result
            if call_idx < total_calls:
                await asyncio.sleep(_DELAY_BETWEEN_CALLS)

            # Optional LLM judge pass
            if judge_model is not None and not result.skipped:
                j_passed, j_reason, j_cost = await _judge_response(
                    judge_model, system, prompt, expected, result.response_text
                )
                result.judge_passed = j_passed
                result.judge_reason = j_reason
                result.judge_cost = j_cost
                label = model.model_id.split("-")[1].capitalize()
                agree = (j_passed == result.passed)
                if j_passed is None:
                    tag = f"{_YELLOW}judge:ERR{_RESET}"
                elif agree:
                    tag = f"{_DIM}judge:{'PASS' if j_passed else 'FAIL'}{_RESET}"
                else:
                    # Disagreement — highlight
                    tag = f"{_YELLOW}judge:{'PASS' if j_passed else 'FAIL'} (disagrees){_RESET}"
                print(f"      └─ {label:<6} {tag}  {j_reason[:80]}", flush=True)
                await asyncio.sleep(_DELAY_BETWEEN_CALLS)

        rows.append(QualityRow(
            tier=tier,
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


def run_dry(
    *,
    skip_sonnet: bool = False,
    skip_opus: bool = False,
    tier_filter: Tier | None = None,
) -> list[QualityRow]:
    """Return placeholder rows without API calls."""
    rows: list[QualityRow] = []
    for tier, desc, _system, _prompt, expected in _filter_tasks(tier_filter):
        rows.append(QualityRow(
            tier=tier,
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
    hdr = f"  {'#':>3}  {'Tier':<6}  {'Task':<40}  {'Haiku':>6}"
    sep = f"  {'─' * 3}  {'─' * 6}  {'─' * 40}  {'─' * 6}"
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
        tier_short = r.tier.value.upper()[:6]
        kw_info = f"{len(r.haiku.keywords_found)}/{len(r.expected_contains)}"
        if r.haiku.keywords_missing and not r.haiku.skipped:
            kw_info += f" miss: {', '.join(r.haiku.keywords_missing[:3])}"

        line = f"  {i:>3}  {tier_short:<6}  {desc_short:<40}  {_status_str(r.haiku):>15}"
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

    # Pass rate — keyword-based (excluding skips)
    rate_line = f"  {'Pass rate (keyword)':>25}"
    for _, results in models:
        evaluated = [r for r in results if r is not None and not r.skipped]
        if evaluated:
            rate = sum(1 for r in evaluated if r.passed) / len(evaluated) * 100
            rate_line += f"  {rate:>9.0f}%"
        else:
            rate_line += f"  {'--':>10}"
    print(rate_line)

    # Pass rate — LLM judge (if any judge results are present)
    has_judge = any(
        r is not None and r.judge_passed is not None
        for _, results in models
        for r in results
    )
    if has_judge:
        rate_line = f"  {'Pass rate (judge)':>25}"
        for _, results in models:
            judged = [r for r in results if r is not None and r.judge_passed is not None]
            if judged:
                rate = sum(1 for r in judged if r.judge_passed) / len(judged) * 100
                rate_line += f"  {rate:>9.0f}%"
            else:
                rate_line += f"  {'--':>10}"
        print(rate_line)

        # Disagreements between keyword and judge
        dis_line = f"  {'Disagreements (kw vs j)':>25}"
        for _, results in models:
            judged = [r for r in results if r is not None and r.judge_passed is not None and not r.skipped]
            disagreements = sum(1 for r in judged if r.passed != r.judge_passed)
            dis_line += f"  {disagreements:>10}"
        print(dis_line)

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

    # Total cost (model calls only)
    cost_line = f"  {'Total cost':>25}"
    for _, results in models:
        total_cost = sum(r.cost for r in results if r is not None)
        cost_line += f"  ${total_cost:>9.6f}"
    print(cost_line)

    if has_judge:
        judge_total = sum(
            r.judge_cost
            for _, results in models
            for r in results
            if r is not None
        )
        print(f"  {'Judge cost':>25}  ${judge_total:>9.6f} (across all models)")

    # Per-tier breakdown — this is the core routing hypothesis test.
    present_tiers = [t for t in (Tier.LIGHT, Tier.MEDIUM, Tier.HEAVY) if any(r.tier == t for r in rows)]
    if present_tiers:
        print(f"\n  {_BOLD}Pass rate by tier{_RESET}")
        hdr_line = f"  {'Tier':>10}  {'N':>3}"
        for name, _ in models:
            hdr_line += f"  {name:>10}"
        print(hdr_line)
        print(f"  {'─' * 10}  {'─' * 3}" + "".join(f"  {'─' * 10}" for _ in models))
        for t in present_tiers:
            tier_rows = [r for r in rows if r.tier == t]
            line = f"  {t.value.upper():>10}  {len(tier_rows):>3}"
            for name, _ in models:
                attr = name.lower()
                results = [getattr(r, attr) for r in tier_rows]
                evaluated = [r for r in results if r is not None and not r.skipped]
                if evaluated:
                    rate = sum(1 for r in evaluated if r.passed) / len(evaluated) * 100
                    line += f"  {rate:>9.0f}%"
                else:
                    line += f"  {'--':>10}"
            print(line)

    # Verdict — tier-aware routing safety check
    print(f"\n  {_BOLD}Verdict{_RESET}")

    def _rate(results: list[ModelResult | None]) -> float | None:
        evaluated = [r for r in results if r is not None and not r.skipped]
        if not evaluated:
            return None
        return sum(1 for r in evaluated if r.passed) / len(evaluated) * 100

    # LIGHT: Haiku must be ≥90% (routing-down hypothesis)
    light_rows = [r for r in rows if r.tier == Tier.LIGHT]
    if light_rows:
        haiku_light = _rate([r.haiku for r in light_rows])
        if haiku_light is not None:
            ok = haiku_light >= 90
            sym = "✓" if ok else "✗"
            color = _GREEN if ok else _RED
            print(f"  {sym} LIGHT → Haiku pass rate: {color}{haiku_light:.0f}%{_RESET} (target ≥90%)")

    # MEDIUM: Sonnet must be ≥90%; Haiku dropoff is expected (validates MEDIUM tier exists).
    medium_rows = [r for r in rows if r.tier == Tier.MEDIUM]
    if medium_rows and any(r.sonnet is not None for r in medium_rows):
        sonnet_med = _rate([r.sonnet for r in medium_rows])
        haiku_med = _rate([r.haiku for r in medium_rows])
        if sonnet_med is not None:
            ok = sonnet_med >= 90
            sym = "✓" if ok else "✗"
            color = _GREEN if ok else _RED
            print(f"  {sym} MEDIUM → Sonnet pass rate: {color}{sonnet_med:.0f}%{_RESET} (target ≥90%)")
        if haiku_med is not None:
            gap = (sonnet_med - haiku_med) if sonnet_med is not None else 0
            msg = f"  ℹ MEDIUM → Haiku pass rate: {haiku_med:.0f}%"
            if sonnet_med is not None:
                msg += f" (gap vs Sonnet: {gap:+.0f}pp — larger gap justifies MEDIUM tier)"
            print(msg)

    # HEAVY: Sonnet must be ≥90%; Haiku should fail often (validates HEAVY tier exists).
    heavy_rows = [r for r in rows if r.tier == Tier.HEAVY]
    if heavy_rows and any(r.sonnet is not None for r in heavy_rows):
        sonnet_heavy = _rate([r.sonnet for r in heavy_rows])
        haiku_heavy = _rate([r.haiku for r in heavy_rows])
        if sonnet_heavy is not None:
            ok = sonnet_heavy >= 90
            sym = "✓" if ok else "✗"
            color = _GREEN if ok else _RED
            print(f"  {sym} HEAVY → Sonnet pass rate: {color}{sonnet_heavy:.0f}%{_RESET} (target ≥90%)")
        if haiku_heavy is not None:
            msg = f"  ℹ HEAVY → Haiku pass rate: {haiku_heavy:.0f}%"
            if sonnet_heavy is not None:
                gap = sonnet_heavy - haiku_heavy
                msg += f" (gap vs Sonnet: {gap:+.0f}pp)"
            print(msg)

    # Per-task failures
    failed = [r for r in rows if not r.haiku.passed and not r.haiku.skipped]
    if failed:
        print(f"\n  {_DIM}Haiku failures ({len(failed)}):{_RESET}")
        for r in failed:
            print(f"    - [{r.tier.value.upper():<6}] {r.task_desc} (missing: {', '.join(r.haiku.keywords_missing)})")

    # Judge vs keyword disagreements — the most actionable signal.
    if has_judge:
        print(f"\n  {_BOLD}Keyword ↔ Judge disagreements{_RESET}")
        any_dis = False
        for r in rows:
            for label, mr in (("Haiku", r.haiku), ("Sonnet", r.sonnet), ("Opus", r.opus)):
                if mr is None or mr.skipped or mr.judge_passed is None:
                    continue
                if mr.passed != mr.judge_passed:
                    any_dis = True
                    kw = "PASS" if mr.passed else "FAIL"
                    ju = "PASS" if mr.judge_passed else "FAIL"
                    color = _YELLOW
                    print(f"    - [{r.tier.value.upper():<6}] {label:<6} {r.task_desc[:45]:<45}  "
                          f"{color}kw={kw} judge={ju}{_RESET}  {mr.judge_reason[:80]}")
        if not any_dis:
            print(f"    {_DIM}(none — keyword and judge fully agree){_RESET}")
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
        out: dict = {
            "passed": r.passed,
            "skipped": r.skipped,
            "missing": r.keywords_missing,
            "cost": round(r.cost, 8),
            "output_tokens": r.output_tokens,
        }
        if r.judge_passed is not None:
            out["judge_passed"] = r.judge_passed
            out["judge_reason"] = r.judge_reason
            out["judge_cost"] = round(r.judge_cost, 8)
        return out

    by_tier: dict[str, dict] = {}
    for t in (Tier.LIGHT, Tier.MEDIUM, Tier.HEAVY):
        tier_rows = [r for r in rows if r.tier == t]
        if not tier_rows:
            continue
        by_tier[t.value] = {
            "n": len(tier_rows),
            "haiku": _model_summary([r.haiku for r in tier_rows]),
            "sonnet": _model_summary([r.sonnet for r in tier_rows]),
            "opus": _model_summary([r.opus for r in tier_rows]),
        }

    output = {
        "summary": {
            "total_tasks": len(rows),
            "haiku": _model_summary([r.haiku for r in rows]),
            "sonnet": _model_summary([r.sonnet for r in rows]),
            "opus": _model_summary([r.opus for r in rows]),
        },
        "by_tier": by_tier,
        "tasks": [
            {
                "tier": r.tier.value,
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
    parser.add_argument(
        "--tier",
        choices=["light", "medium", "heavy"],
        help="Run only tasks of the given tier (default: all tiers)",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Also run an LLM judge on each response (independent of keyword matching)",
    )
    parser.add_argument(
        "--judge-model",
        choices=["sonnet", "opus"],
        default="sonnet",
        help="Which model to use as the LLM judge (default: sonnet)",
    )
    args = parser.parse_args()

    skip_sonnet = args.skip_sonnet or args.haiku_only
    skip_opus = args.skip_opus or args.haiku_only
    tier_filter = Tier(args.tier) if args.tier else None
    judge_model = None
    if args.judge:
        judge_model = OPUS if args.judge_model == "opus" else SONNET

    if args.live:
        rows = asyncio.run(run_live(
            skip_sonnet=skip_sonnet,
            skip_opus=skip_opus,
            tier_filter=tier_filter,
            judge_model=judge_model,
        ))
    else:
        rows = run_dry(
            skip_sonnet=skip_sonnet, skip_opus=skip_opus, tier_filter=tier_filter
        )

    if args.json:
        print_json(rows)
    else:
        print_report(rows, is_dry=not args.live)


if __name__ == "__main__":
    main()
