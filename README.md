# agentmux

**Token-efficient model router for Claude — same performance, fewer tokens.**

## What it does

Most Claude API requests don't need the most expensive model. `agentmux` classifies task complexity in <1ms and routes to the cheapest model that can handle it — then compacts conversation history to cut token waste further.

```
Your prompt → [Classifier] → LIGHT/MEDIUM/HEAVY → Haiku/Sonnet/Opus → Response
                                                         ↓
                                              [Compactor] → pruned context
```

**Target**: ≥95% pass rate maintained, ≥40% cost reduction.

## Benchmark results

23 coding tasks across all three tiers, evaluated with both keyword matching and an independent LLM judge (Sonnet). Judge pass rate is the primary metric — it catches both keyword false-positives (response truncated but keywords present) and false-negatives (correct answer using different phrasing).

### LIGHT (10 tasks) — file reads, error explanations, type hints, git ops

| Model | Pass Rate | Total Cost | Relative Cost |
|-------|-----------|------------|---------------|
| Haiku 4.5 | 90% | $0.007 | **1x** |
| Sonnet 4.6 | 100% | $0.018 | 2.8x |
| Opus 4.6 | 100% | $0.113 | **16x** |

### MEDIUM (8 tasks) — bug fixes, decorators, unit tests, query optimization

| Model | Keyword Pass | Judge Pass | Total Cost |
|-------|-------------|------------|------------|
| Haiku 4.5 | 100% | **100%** | $0.010 |
| Sonnet 4.6 | 88% | **100%** | $0.059 |

Sonnet's one keyword failure (ISO-8601 parser) was a false negative — judge confirmed the code was correct but used a different parsing approach than expected keywords. Cost ratio: Sonnet **5.9x** Haiku.

### HEAVY (5 tasks) — race conditions, rate limiter design, cache debugging, migration strategy

| Model | Keyword Pass | Judge Pass | Total Cost |
|-------|-------------|------------|------------|
| Haiku 4.5 | 100% | **100%** | $0.015 |
| Sonnet 4.6 | 100% | **100%** | $0.064 |

Cost ratio: Sonnet **4.3x** Haiku.

### Key findings

1. **Haiku 4.5 matches Sonnet across all tiers** — 100% judge pass rate on MEDIUM and HEAVY. The cost gap (4-6x) is real savings with no quality loss on these tasks.
2. **Keyword evaluation is noisy on harder tasks** — 40% error rate on HEAVY in the initial run (before max_tokens fix and judge). LLM judge is essential for trustworthy benchmarking.
3. **max_tokens matters** — initial HEAVY run at 512 tokens caused truncation artifacts that masked the true results. Bumped to 1024.
4. **Caveats**: 23 tasks total (small sample), all single-turn isolated prompts (no multi-turn or codebase context), tasks skew toward well-known patterns. Real-world differentiation may emerge on longer, messier tasks.

## Architecture

| Tier | Default Model | When |
|------|---------------|------|
| LIGHT | Haiku 4.5 | File reads, lint, typos, git ops, explain errors |
| MEDIUM | Sonnet 4.6 | Single-file refactor, write tests, fix bugs |
| HEAVY | Sonnet 4.6 | Multi-file architecture, migrations, complex debugging |

### Two-stage classifier (zero-cost first)

1. **Rule-based** — regex/heuristic, <1ms, catches ~70% of tasks (free)
2. **LLM fallback** — Haiku with max_tokens=10, ~$0.0001 per classification

Safety policy: if uncertain, route UP. A false positive (LIGHT → HEAVY) wastes a little money. A false negative (HEAVY → LIGHT) ruins output quality.

## Quick start

```python
from agentmux import AgentMux

mux = AgentMux(api_key="sk-ant-...")

# Automatically classifies and routes to the right model
response = await mux.route(
    messages=[{"role": "user", "content": "Fix the typo in this variable name: vlaue"}],
    system="You are a code assistant.",
)
```

## Roadmap

### Done

- [x] Two-stage classifier (rule-based + Haiku LLM fallback)
- [x] Model router with usage tracking and cost comparison
- [x] Basic compaction (tool truncation, code dedup, old turn summarization)
- [x] Agent SDK wrapper (`mux_query`, `recommend_model`)
- [x] Quality benchmark — 3-model comparison on LIGHT tasks
- [x] MEDIUM/HEAVY benchmarks — 23 tasks across all tiers, judge-validated
- [x] LLM judge — independent Sonnet-based evaluation alongside keyword matching

### Next: Context optimization (priority)

Context compaction is the key differentiator. Model routing alone saves money on per-request costs, but long conversations accumulate massive token waste in repeated context. This is where the real savings compound.

- [ ] **Smart pruning** — drop low-signal turns (acks, confirmations, status updates) from history
- [ ] **Semantic dedup** — detect when the same information appears across multiple turns and collapse
- [ ] **Adaptive summarization** — summarize old turns proportionally to their distance from the current task
- [ ] **Tool result compression** — aggressive truncation of verbose tool outputs (file listings, logs, stack traces)
- [ ] **Multi-turn benchmarks** — validate routing on tasks requiring conversation context (the real differentiator between models)
- [ ] **Larger task set** — expand beyond well-known patterns to test domain-specific and ambiguous prompts

## License

MIT
