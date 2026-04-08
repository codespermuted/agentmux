# CLAUDE.md — agentmux

## What is this project?

agentmux is a token-efficient model routing middleware for the Anthropic Claude API. It classifies task complexity and routes each request to the cheapest model that can handle it, cutting API costs by 40-60% without degrading output quality.

**Core value proposition**: Same performance, fewer tokens, lower cost.

## Architecture

```
User prompt → [Classifier] → Tier → [Model Selector] → Anthropic API → Response
                  │                                            │
           Rule-based (free)                          [Usage Tracker]
           + Haiku fallback (~$0.001)                 [Compactor]
```

### Three tiers

| Tier   | Default Model | When                                                       |
|--------|---------------|------------------------------------------------------------|
| LIGHT  | Haiku 4.5     | File reads, lint/format, typos, git ops, explain errors    |
| MEDIUM | Sonnet 4.6    | Single-file refactor, write tests, fix bugs, code review   |
| HEAVY  | Sonnet 4.6    | Multi-file architecture, migrations, complex debugging     |

User can override HEAVY → Opus if they want maximum capability.

### Key design decisions

1. **Safety over savings**: If the classifier is uncertain, route UP to a more capable model. A false negative (HEAVY classified as LIGHT) ruins output quality. A false positive (LIGHT classified as HEAVY) only wastes a little money.

2. **Two-stage classifier**: Rule-based regex/heuristic first (zero cost, <1ms, catches ~70% of tasks). LLM fallback via Haiku only when uncertain (~$0.001 per classification).

3. **Drop-in replacement**: The API should mirror Anthropic's `client.messages.create()` as closely as possible. Minimum friction to adopt.

4. **Classification cost must be negligible**: Using Haiku with max_tokens=10 for classification costs ~$0.0001. This is <0.01% of the actual request cost.

## Tech stack

- Python 3.10+
- anthropic SDK (pip install anthropic)
- No heavy dependencies — keep it lightweight
- pytest + pytest-asyncio for tests
- Optional: claude-agent-sdk for Agent SDK wrapper

## Directory structure

```
agentmux/
├── CLAUDE.md              ← you are here
├── README.md              ← user-facing docs with benchmark results
├── LICENSE                 ← MIT
├── pyproject.toml          ← hatchling build, project metadata
├── src/agentmux/
│   ├── __init__.py         ← public API exports
│   ├── config.py           ← Tier enum, ModelSpec, cost table, MuxConfig
│   ├── classifier.py       ← rule-based + LLM fallback classifier
│   ├── router.py           ← AgentMux class: classify → route → track
│   ├── compaction.py       ← conversation history compression
│   └── agent.py            ← optional Agent SDK wrapper (mux_query)
├── tests/
│   ├── test_classifier.py  ← classifier accuracy tests (most critical)
│   ├── test_compaction.py  ← compaction strategy tests
│   └── test_router.py      ← router integration tests (mocked API)
├── benchmarks/
│   └── bench_routing.py    ← "always Sonnet" vs "agentmux" comparison
└── examples/
    └── demo_session.py     ← runnable demo with offline + live modes
```

## Implementation guide

### Phase 1: Core (MVP)

**config.py**
- `Tier` enum: LIGHT, MEDIUM, HEAVY
- `ModelSpec` dataclass: model_id, input/output cost per M tokens, cache costs, max_context
- Cost table with Haiku 4.5, Sonnet 4.6, Opus 4.6 (prices as of 2026-04)
- `MuxConfig` dataclass: tier→model mapping, fallback_model, classifier_model, verbose flag

**classifier.py**
- `classify_rule_based(prompt) → ClassificationResult | None`
  - LIGHT patterns: read/cat/show + filepath, ls/find/grep, lint/format, typo/rename, add type hints/docstring, explain error, git status/log/diff/add/commit
  - HEAVY patterns: refactor/redesign/architect/restructure, multi-file, migrate/migration, implement+system/service/pipeline+from scratch, debug+complex/race condition/memory leak
  - Short prompts (≤5 words) with light signal → LIGHT
  - Multiple heavy signals or ≥3 file references → HEAVY with higher confidence
  - Returns None if uncertain (→ triggers LLM fallback)
- `ClassificationResult` dataclass: tier, confidence (0-1), reason, used_llm flag
- LLM classifier system prompt + message builder + response parser
- **Critical**: confidence threshold for rule-based = 0.60. Below that → LLM fallback.

**router.py**
- `AgentMux` class:
  - `__init__(config, api_key)` — creates anthropic.AsyncAnthropic client
  - `classify(prompt)` — rule-based → LLM fallback pipeline
  - `route(messages, system, max_tokens, tools, tier_override, **kwargs)` → anthropic Message
  - `route_stream(...)` → AsyncIterator for streaming
  - Tracks every request in `UsageStats` with actual cost vs baseline (always-Sonnet) cost
- `UsageRecord` dataclass: tier, model_used, input/output tokens, actual/baseline cost, latency
- `UsageStats`: aggregate stats, savings_pct, tier_breakdown, summary() method
- Cost estimation: `(tokens / 1M) * cost_per_mtok` for input, output, cache_read, cache_write

### Phase 2: Compaction

**compaction.py**
- `compact(messages, keep_recent=6, ...) → CompactionResult`
- Three strategies applied in order:
  1. **Tool result truncation**: Long successful tool results → keep first 500 chars + "[truncated]"
  2. **Code block dedup**: Hash code blocks, replace duplicates with "[duplicate of previously shown code]"
  3. **Old turn summarization**: Messages older than `keep_recent` → single summary message
- `CompactionResult`: compacted messages, original/compacted token estimates, savings_pct

### Phase 3: Agent SDK wrapper

**agent.py**
- `mux_query(prompt, options, config)` — drop-in for `claude_agent_sdk.query()`
- `recommend_model(prompt)` — classify-only, returns dict with tier/model/cost info
- Agent SDK is optional dependency; graceful ImportError if not installed

## Testing strategy

### Classifier tests (most important)
- Parametrized tests for LIGHT tasks (15+ examples): file reads, git ops, lint, typos, explain
- Parametrized tests for HEAVY tasks (8+ examples): refactor, migrate, multi-file, from scratch
- Parametrized tests for UNCERTAIN tasks: ambiguous prompts that should return None or low confidence
- **No false negatives allowed in tests**: every known HEAVY task must classify as HEAVY

### Compaction tests
- Tool truncation: long successful results get shortened, short messages preserved, user messages untouched
- Summarization: no change when few messages, old turns summarized, recent turns preserved verbatim
- Dedup: duplicate code blocks replaced, unique blocks preserved, short blocks ignored
- Full pipeline: savings_pct > 0 for long conversations

### Router tests (mocked)
- Mock anthropic client to test routing logic without real API calls
- Verify correct model is selected per tier
- Verify usage tracking math

## Benchmark plan

**benchmarks/bench_routing.py**:
- 50-100 real coding prompts with known expected complexity
- Compare: always-Sonnet baseline vs agentmux routing
- Report: pass rate, total tokens, total cost, avg latency
- Target: pass rate ≥ 95%, cost reduction ≥ 40%

## Code style

- Type hints everywhere
- Docstrings on all public functions (Google style)
- f-strings, not .format()
- dataclasses over plain dicts for structured data
- async/await for all API calls
- No print() in library code except when verbose=True

## Anthropic API reference (for classifier cost table)

```
Haiku 4.5:   input $0.80/MTok,  output $4.00/MTok,  cache_read $0.08/MTok
Sonnet 4.6:  input $3.00/MTok,  output $15.00/MTok,  cache_read $0.30/MTok
Opus 4.6:    input $15.00/MTok, output $75.00/MTok,  cache_read $1.50/MTok
```

## Legal constraints

- Do NOT use "Claude Code" or "Claude Code Agent" in branding
- "Powered by Claude" or "Claude Agent" is allowed
- API key auth only — do NOT use claude.ai subscription auth in the product
- MIT license
