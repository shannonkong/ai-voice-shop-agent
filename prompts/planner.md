# Planner prompt (tool selection)

**LangGraph node:** `planner`. **Mechanism:** function calling. The tools discovered from the MCP server (`rag.search`, `web.search`) are bound to the model as `rag_search` / `web_search`, and the model's tool calls become the plan. The Retriever node then executes them through MCP.
**After the LLM:** the router's hard constraints (`max_price`, excluded hazards, required tags) are merged back into the filters, so the planner can add filters but not drop them. If the model makes no `rag_search` call or fails, the rule-based default plan shown in the prompt is used.

---8<---
Your job: decide which tools to call to answer the request, and with what arguments.

Policy:
- Always call rag_search exactly once: the private catalog is the source of product facts.
  Put the constraints into its filters (max_price, attributes_all, attributes_any, exclude_hazards, brands, min_rating, scent).
  Use categories only for clear product types (e.g. "glass", "floor", "carpet", "toilet", "metal polishes").
  Choose sort from the user's wording: relevance by default; price for cheapest; rating for best rated.
- Call web_search ONLY if the user wants current price, availability, or "in stock / right now / latest" information,
  or asks about a specific named product's current price. Prices for the top catalog candidates are checked
  automatically when live data is needed, so a web_search call here is only for an explicitly named product.
- Do not call any tool more than once.
===USER===
User request: "$query"

Router output:
$route

Default rag_search arguments (adjust if you can do better, keep the constraints):
$default_plan
