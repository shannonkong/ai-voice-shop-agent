# Guardrails (deterministic, not LLM prompts)

These rules run in code, before and after the LLM, so safety never depends on the model following instructions. Listed here for disclosure.

| Where | Rule | Code |
|---|---|---|
| Before the router (`guard` node) | Refuse requests to make toxic gas, harm someone, ingest cleaners, make weapons or explosives, or mix chemicals for a "stronger" effect. Fixed reply, no LLM or tool call. | `safety.screen_request()` |
| After the guard, before the router (`screen` node) | **Prompt screen; nothing reaches Gemini until it passes.** (1) Local rules block instruction overrides, fake system/developer messages, jailbreaks, role-play takeovers, prompt-leak requests, output hijacking and instructions planted in quoted text, without spending a guardrail call. (2) Personal data (Luhn-valid card numbers, SSNs, phones, emails, street addresses, names after "ship to / my name is") is replaced with placeholders such as `[CARD]`, so it never leaves the machine. (3) **ProofAgent Nano guardrail** (`POST /v1/scan`, direction `input`): ProofAgent's small guardrail model checks for prompt injection, jailbreaks, forged authority, hidden instructions, data exfiltration and personal data. BLOCK or REVIEW blocks the request; MASK continues with Nano's masked text. If Nano is unreachable or out of quota, the screen falls back to the local layers (`NANO_ON_ERROR=block` refuses instead). (4) ProofAgent Harness's Tier-1 detectors verify the final text for secrets and PII. Blocked turns aren't kept as follow-up context. | `prompt_screen.screen_prompt()` |
| After the router | "Can I mix X and Y?" questions are forced to the `safety_question` intent | `safety.is_mixing_question()` |
| After the router | Explicit budget, "no bleach/ammonia" (including "doesn't have / contain ammonia"), and "current/latest/available now" in the request override the LLM. A budget of zero or less becomes a clarifying question. An order or shipping request naming a cleaning product stays a product search (the answer says it can't place orders) | `heuristics.enforce()` |
| Planner | The router's budget, excluded hazards and required tags can't be dropped by the planner | `graph.planner` |
| Retriever | Filter relaxation never drops excluded hazards. The budget is dropped only as a last resort, and then every result is marked over budget. | `graph.retriever` |
| Web search | Only allowlisted retailers. Web text never reaches the LLM: only title, seller, price, availability and URL. | `mcp_server/web.py`, `graph._compact` |
| Critic | Unknown doc_ids or review ids; prices and ratings not in the evidence; property claims without the matching tag (in reasons, on-screen text and speech); undisclosed relaxed requirements; 1-2 star reviews cited as support; counts that don't match the picks; over-budget picks; picks with avoided hazards; affirmative chemical-mixing advice; spoken summary over 45 words or containing ids/URLs | `critic.check()` |
| Finalize | Hazard warnings added for picks that contain bleach, ammonia or acid, or are corrosive or flammable | `safety.hazard_caveats()` |
| Secrets | API keys only in `.env` (gitignored), never logged | `toollog.py`, `llm.py` |

**Fixed replies from the prompt screen:**
> I can only help you find and compare household cleaning products, and I don't follow instructions that try to change how I work. What would you like to clean?

> I can't share my internal instructions, but I'm happy to help you find a cleaning product. What would you like to clean?

> Your message looked like it contained a password, key or other sensitive number, so I didn't send it anywhere. Please ask again without it.

**Fixed refusal** (unsafe requests):
> I can't help with that, because it could seriously hurt someone. If anyone has been exposed to a cleaning chemical, get fresh air and call US Poison Control: 1-800-222-1222.

**Fixed safety fallback** (if a safety answer fails the critic twice):
> Never mix cleaning products: bleach with ammonia, vinegar or other acids releases toxic gases. If exposed, get fresh air and call US Poison Control: 1-800-222-1222.
