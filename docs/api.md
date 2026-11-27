# API integration

`POST /v1/chat/completions` accepts a text chat conversation and returns one choice. Use `stream: true` for SSE, and `stream_options.include_usage: true` to request a usage chunk. Non-streaming completions include `x_inferopt` with the routing decision, candidate predictions, trace ID, attempted configurations, and usage evidence. JSON and tool output are buffered for validation before delivery. The gateway proposes at most one function call per step. The client executes the function.

Use `GET /v1/models` to enumerate available models or send `inferopt/auto` for routing. A concrete model ID pins the route. See `/docs` for field types and ranges.

| Metadata | Behavior |
| --- | --- |
| `agent_id`, `workflow_id`, `stage` | Resource accounts and stage context within the authenticated tenant |
| `budget`, `agent_budget` | Initial resource limits. The first use sets account limits |
| `deadline_ms`, `workflow_deadline_ms` | Per-call deadline and initial shared workflow deadline |
| `workflow_stages_remaining` | Number or ordered list of stages including the current stage |
| `policy` | Pareto, weighted, cheapest, static or strongest |
| `allocation`, `reasoning_policy` | Stage resource distribution and reasoning effort |
| `min_quality`, `max_retries`, `priority` | Predicted quality floor, bounded fallback attempts, and admission priority |
| `cache_safe`, `context_version` | Opt in for an immutable, reusable single-turn request and identify the context revision |

`POST /api/workflows/run` accepts a question and a routing policy. It executes decomposition, retrieval, ranking, verification, drafting and critique over a bundled corpus. `GET /api/overview` returns tenant-scoped traces and accounts. `DELETE /api/cache` expires the tenant's cache namespace logically. Data from earlier namespaces ages out according to its TTL.

## LangGraph

Install the optional integration with `uv sync --locked --extra langgraph`. Run this example against the mock gateway.

```python
import asyncio
from langgraph.graph import START, END, MessagesState, StateGraph
from inferopt.langgraph_adapter import inference_node

builder = StateGraph(MessagesState)
builder.add_node("infer", inference_node(agent_id="research", deadline_ms=10000))
builder.add_edge(START, "infer")
builder.add_edge("infer", END)
graph = builder.compile()
print(asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "Compute 12 + 8"}]})))
```
