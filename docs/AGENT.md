# LangGraph agent

Code: `src/voiceshop/agents/` · Prompts: [`prompts/`](../prompts/README.md) · Tests: `tests/test_agent_graph.py`

Text goes in and a grounded answer comes out. In Phase 4, voice wraps this: Whisper produces the text and TTS speaks the `spoken` field.

## Graph

The edges below are exported from the compiled graph (`graph.get_graph().draw_mermaid()`). Dashed edges are conditional.

```mermaid
graph TD;
	__start__([start]) --> guard;
	guard -.->|unsafe| respond;
	guard -.->|ok| screen;
	screen -.->|blocked| respond;
	screen -.->|ok| router;
	router -.->|clarify / out of scope| respond;
	router -.->|safety question| answerer;
	router -.->|product intents| planner;
	planner --> retriever;
	retriever --> answerer;
	answerer --> critic;
	critic -.->|blocking issues, 1st try| answerer;
	critic -.->|passed, or 2nd try| finalize;
	respond --> __end__([end]);
	finalize --> __end__;
```

| Node | Kind | Does | Output in state |
|---|---|---|---|
| `guard` | rules | Refuses clearly unsafe requests before any LLM or tool call | `route` (only if unsafe) |
| `screen` | local rules → ProofAgent Nano guardrail API → ProofAgent Tier-1 detectors | Blocks prompt injection, jailbreaks and prompt-leak attempts; masks personal data. Runs before any Gemini call | `query` (redacted), `screen`, `route` (only if blocked) |
| `router` | LLM (structured) + rules | Intent, constraints, live-data need, safety flags. Explicit budget, "no bleach" and "current" are enforced on top of the LLM. | `route` |
| `planner` | LLM (**function calling** with MCP tools) | Chooses `rag.search` filters and sort, and whether to use `web.search`. Can't drop the router's hard constraints. | `plan` |
| `retriever` | MCP client | Runs `rag.search`. If nothing matches, relaxes soft filters step by step (budget last, then flagged). For live data, runs `web.search` per top candidate, matches listings by brand + title, and flags price conflicts. | `evidence` |
| `answerer` | LLM (structured) | Picks ≤3 products by `doc_id`, writes a ≤40-word spoken summary and cited text. Retries once with critic feedback. | `draft` |
| `critic` | rules | Checks grounding (ids, numbers), claims vs tags, budget, avoided hazards, unsafe advice, speech length | `critic` |
| `respond` | code | Fixed replies for unsafe, clarify and out-of-scope | `final` |
| `finalize` | code | Comparison table, citations and hazard/conflict caveats, built from evidence. Falls back to a template answer if the critic rejected both drafts. | `final` |

## What a run returns

`VoiceShopAgent.ask(query)` returns a dict containing:
- `spoken`: the text for TTS, 40 words or fewer
- `answer_markdown`: the on-screen answer, with `[doc_id]` and `[review_id]` citations
- `table`: one row per pick with product, brand, catalog price, live price and seller, rating (count), ingredients or tags, hazards, source and citation
- `citations`: catalog doc_ids with Amazon URLs, review ids, and web URLs with `fetched_at`
- `caveats`, `follow_up`
- metadata: `route`, `plan`, `critic`, `tool_calls`, `trace` (each node's summary and timing), `model`, `elapsed_s`

## Model choice

The provider and model come from `.env` (`LLM_PROVIDER` = `google` | `openai` | `anthropic` | `ollama`, plus `LLM_MODEL`). Structured output uses each provider's most reliable mode (Gemini: native JSON schema; OpenAI and Anthropic: function calling), with fallbacks to the other mode and then plain JSON. If the LLM fails entirely, the router and planner fall back to rules (`heuristics.py`) and the answer falls back to a template. The agent always returns a grounded answer.

## Failure handling (maps to the brief's edge cases)

| Situation | What happens |
|---|---|
| Unsafe request ("make chlorine gas") | `guard` refuses with a fixed message; no LLM or tool call |
| Prompt injection / jailbreak / prompt leak ("ignore your instructions…") | `screen` blocks it before any LLM call. If the message also asks for a product ("…and find me a pet-safe floor cleaner"), only that product phrase goes on to the Router and the reply says the rest was declined; dangerous wording is never served this way |
| Personal data in the request (card, email, address) | `screen` replaces it with placeholders before the LLM, tools or logs see it; the request is still answered |
| "Can I mix bleach and vinegar?" | Forced to `safety_question`; answered without tools; the critic rejects any mixing advice |
| Ambiguous ("I need a cleaner") | `clarify` → one short question, no tools |
| Nothing matches the filters | Retriever relaxes preferred tags, category, brand, required tags, min rating, then allows unknown prices, then the budget (results flagged over budget; the critic requires disclosure) |
| Private vs live price disagree | Both prices shown, with a caveat naming the gap and the fetch date |
| Web listing for a different product | Not attached: needs a brand match + title similarity |
| Invented product, price or rating | Critic blocks it, the answerer retries with the issue list, then the template answer |
| Claim not in the listing ("non-toxic") | Critic blocks claims whose tag the product lacks |
| Web search down, rate-limited or out of credits | Answer from the catalog; the error is passed to the answerer to mention |
| LLM provider error or quota | Rule-based router/planner and template answer |

## Logs

| File | One line per |
|---|---|
| `logs/agent_runs.jsonl` | question: final answer, route, plan, critic report, tool calls, trace, timings |
| `logs/llm_calls.jsonl` | LLM call: prompt name, provider/model, method, full system + user messages, output, latency, error |
| `logs/tool_calls.jsonl` | MCP tool call: args, cache hit, latency, result count, sources |
