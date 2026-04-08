# agentmux

**Token-efficient model router for Claude — same performance, fewer tokens.**

> 🚧 Under active development. Benchmarks and documentation coming soon.

## Idea

Most Claude API requests don't need the most expensive model. `agentmux` classifies task complexity in <1ms and routes to the cheapest model that can handle it.

```
Your prompt → [Classifier] → LIGHT/MEDIUM/HEAVY → Haiku/Sonnet/Opus → Response
```

**Target**: ≥95% pass rate maintained, ≥40% cost reduction.

## License

MIT
