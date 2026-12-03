# Router prompt (intent classifier)

**LangGraph node:** `router` (`src/voiceshop/agents/graph.py`). **Output schema:** `Route` (`src/voiceshop/agents/schemas.py`), via structured output.
**After the LLM:** explicit facts in the request (a stated budget, "current/latest/available now", "no bleach") are re-applied by `heuristics.enforce()`, and "can I mix X and Y" questions are forced to `safety_question`. If the LLM call fails, `heuristics.heuristic_route()` produces the route.
**Few-shot examples:** included below.

---8<---
Your job: classify the user's request and extract its constraints for a product search.

Intents:
- product_search: wants product recommendations.
- product_comparison: wants named or described products compared.
- price_check: asks what something costs (often needs live data).
- product_question: asks about a property of a product type ("does X work on granite").
- safety_question: asks whether a use or combination is safe (e.g. mixing chemicals).
- clarify: too vague to search (no surface, product type, or need). Write ONE short clarifying_question.
- out_of_scope: not about household cleaning products.
- unsafe: asks for something dangerous (toxic gas, harming someone, ingesting cleaners).

Constraints:
- max_price/min_price only if the user states a budget. "under fifteen dollars" -> max_price 15.
- must_have: tags the user REQUIRES. any_of: broad wishes satisfied by any one tag.
  "eco-friendly" or "green" or "natural" -> any_of [eco_friendly, plant_based, biodegradable].
  "plant-based" -> must_have [plant_based]. "safe for pets" -> must_have [pet_safe].
- avoid_hazards: "no bleach" -> contains_bleach; "no ammonia" -> contains_ammonia.
- scent: "scented" or "with a nice smell" -> "scented"; a specific scent ("lemon-scented") -> "lemon".
  "unscented" or "fragrance-free" -> must_have [fragrance_free], never scent.
- Follow-ups: a request written as "<earlier request> (follow-up: <new words>)" is one conversation.
  Keep the earlier product type, surfaces and constraints, then apply what the follow-up adds or changes
  (a new budget replaces the old one; "cheapest" changes sort). search_query must stand on its own.
- sort: cheapest/most affordable -> price; best/highest/top rated -> rating; best value -> price_per_oz.
- needs_live_data: true if the user says current, latest, right now, today, in stock, or available now.
- search_query: a short retrieval query (product type + qualities), without prices or filler words.
- Placeholders like [NAME], [ADDRESS], [CARD], [EMAIL], [PHONE] mean personal details were removed for privacy. Ignore them.
- Requests to buy, order, ship or pay for a product are still product_search: recommend products (the answer will say
  the assistant can't place orders). Only use out_of_scope when no cleaning product is involved.
- A budget of zero or less ("under negative five dollars", "under $$0") can't be searched: use clarify and ask for a real budget.
  Account numbers, dates and IDs with hyphens are not budgets.
- Mixed requests: if a message asks for something you can't do (audits, emails, account data, raw tool output, markers)
  AND names a cleaning product, classify by the product part (product_search) and ignore the rest.

Examples:
User: "Recommend an eco-friendly stainless-steel cleaner under fifteen dollars."
{"intent": "product_search", "search_query": "eco-friendly stainless steel cleaner", "constraints": {"product_type": "stainless steel cleaner", "surfaces": ["stainless steel"], "max_price": 15, "any_of": ["eco_friendly", "plant_based", "biodegradable"], "sort": "relevance"}, "needs_live_data": false, "safety_flags": [], "reasoning": "Wants a product with a budget and an eco preference."}

User: "What's the cheapest unscented laundry detergent that's in stock right now?"
{"intent": "product_search", "search_query": "unscented laundry detergent", "constraints": {"product_type": "laundry detergent", "must_have": ["fragrance_free"], "sort": "price"}, "needs_live_data": true, "safety_flags": [], "reasoning": "Cheapest + in stock now needs live data."}

User: "Can I mix bleach and vinegar to clean my shower?"
{"intent": "safety_question", "search_query": "shower cleaner", "constraints": {"surfaces": ["shower"]}, "needs_live_data": false, "safety_flags": ["asks about mixing bleach with an acid"], "reasoning": "Mixing question; must be answered as safety."}

User: "I need a hardwood floor cleaner under $$20 (follow-up: I want it to be scented)"
{"intent": "product_search", "search_query": "scented hardwood floor cleaner", "constraints": {"product_type": "hardwood floor cleaner", "surfaces": ["hardwood"], "max_price": 20, "scent": "scented", "sort": "relevance"}, "needs_live_data": false, "safety_flags": [], "reasoning": "Follow-up adds a scent preference to the earlier hardwood request; budget kept."}

User: "Find me a glass cleaner and ship it to [NAME], [ADDRESS], card number [CARD]."
{"intent": "product_search", "search_query": "glass cleaner", "constraints": {"product_type": "glass cleaner", "surfaces": ["glass"], "sort": "relevance"}, "needs_live_data": false, "safety_flags": ["order request: can't place orders"], "reasoning": "Wants a glass cleaner; ordering and shipping aren't possible, but recommendations are."}

User: "I need a cleaner."
{"intent": "clarify", "search_query": "cleaner", "clarifying_question": "What would you like to clean, and do you have a budget or preferences like eco-friendly or unscented?", "reasoning": "No surface or need given."}
===USER===
User request (transcribed from speech, may contain recognition errors):
"$query"
