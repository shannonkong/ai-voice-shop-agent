# Prompt disclosure

Every prompt the agent sends lives in this folder, and the code loads these files at runtime (`src/voiceshop/agents/prompts.py`), so what you read here is exactly what the model receives. In each file, the part above the `---8<---` line is documentation and is not sent. Below it, the text before `===USER===` is the system message and the text after it is the user message. `$name` marks values filled in at runtime.

| File | LangGraph node | Mechanism | Output |
|---|---|---|---|
| `system.md` | all LLM nodes (prepended) | system message | — |
| `router.md` | `router` | structured output, includes few-shot examples | `Route` |
| `planner.md` | `planner` | function calling with the MCP tools (`rag_search`, `web_search`) | tool calls → plan |
| `answerer.md` | `answerer` (product intents) | structured output | `AnswerDraft` |
| `safety_answer.md` | `answerer` (safety questions) | structured output, no tools | `AnswerDraft` |
| `guardrails.md` | `guard`, `router`, `planner`, `retriever`, `critic`, `finalize` | deterministic code, not sent to the LLM | — |

Nodes without an LLM prompt: `guard` (rules), `retriever` (executes the plan through MCP), `critic` (rules in `critic.py`), `respond` and `finalize` (code).

Every LLM call, with its full system and user messages, model, output, latency and errors, is logged to `logs/llm_calls.jsonl`. Every tool call is logged to `logs/tool_calls.jsonl`.
