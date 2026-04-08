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

## Early benchmark results

10 LIGHT coding tasks (file reads, error explanations, type hints, git ops, etc.) tested across all three models:

| Model | Pass Rate | Total Cost | Relative Cost |
|-------|-----------|------------|---------------|
| Haiku 4.5 | 90% | $0.007 | **1x** |
| Sonnet 4.6 | 100% | $0.018 | 2.8x |
| Opus 4.6 | 100% | $0.113 | **16x** |

**Conclusion**: Haiku matches Opus on 9/10 LIGHT tasks at 1/16th the cost. Routing LIGHT tasks to Haiku is safe. Full benchmark with MEDIUM/HEAVY tasks in progress.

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

### Next: Context optimization (priority)

Context compaction is the key differentiator. Model routing alone saves money on per-request costs, but long conversations accumulate massive token waste in repeated context. This is where the real savings compound.

- [ ] **Smart pruning** — drop low-signal turns (acks, confirmations, status updates) from history
- [ ] **Semantic dedup** — detect when the same information appears across multiple turns and collapse
- [ ] **Adaptive summarization** — summarize old turns proportionally to their distance from the current task
- [ ] **Tool result compression** — aggressive truncation of verbose tool outputs (file listings, logs, stack traces)
- [ ] **MEDIUM/HEAVY benchmarks** — validate routing accuracy on harder tasks (refactors, multi-file, debugging)

## License

MIT
