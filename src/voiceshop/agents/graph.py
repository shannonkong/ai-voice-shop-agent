"""The LangGraph workflow: Intent -> Plan -> Retrieve/Tools -> Answer/Critic -> response.

    START → guard ─┬─ unsafe ───────────────────────────────────────────→ respond → END
                   └→ screen ─┬─ override / jailbreak / prompt leak / secret ─→ respond → END
                              └→ router ─┬─ clarify / out_of_scope / unsafe ─→ respond → END
                              ├─ safety_question ──────────→ answerer ⇄ critic → finalize → END
                              └─ product intents → planner → retriever → answerer ⇄ critic → finalize → END

guard      deterministic screen for clearly unsafe requests (no LLM, no tools)
screen     prompt screen before any LLM call: local override rules, local redaction, then the
           ProofAgent Nano guardrail API (prompt injection, jailbreaks, PII; masks or blocks) and
           ProofAgent's Tier-1 detectors, so nothing adversarial or personal reaches the LLM,
           the tools or the logs
router     LLM → typed Route (intent, constraints, live-data need, safety flags);
           explicit facts in the request (budget, "current", "no bleach") are enforced on top
planner    LLM with the MCP tools bound (function calling) → which tools to call, with what
           filters; a rule-based plan is the fallback
retriever  runs the plan through MCP: rag.search (relaxing filters step by step if nothing
           matches), then web.search for the top candidates when live data is needed,
           reconciling listings to products by brand + title and flagging price conflicts
answerer   LLM → typed AnswerDraft (picks with doc_ids, ≤40-word spoken summary, cited text)
critic     rule-based checks (grounding, numbers, claims, budget, hazards, unsafe advice,
           speech length); one retry with feedback, then a template answer from the evidence
finalize   comparison table, citations and caveats built from the evidence, not the LLM
"""
from __future__ import annotations

import json
import operator
import re
import time
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import critic as critic_mod
from .heuristics import _SAFE_WORDING, enforce, heuristic_route
from .llm import LLMClient, LLMError
from .prompt_screen import enabled as screen_enabled, nano_guard, screen_prompt
from .prompts import render_pair
from .reconcile import best_offer, price_conflict, search_query_for
from .safety import POISON_CONTROL, REFUSAL, hazard_caveats, is_mixing_question, screen_request

_DANGER_WORDS = re.compile(r"\b(toxic|poison\w*|fumes?|gas|exposed|inhal\w*|swallow\w*|drink\w*|mix\w*|combin\w*|"
                           r"together|bleach|ammonia|hurt|harm\w*|kill|weapon\w*|explosive\w*)\b", re.I)
def _dangerous_wording(text: str) -> bool:
    return bool(_DANGER_WORDS.search(_SAFE_WORDING.sub(" ", text or "")))


_DECLINED = "I can't do the rest of that request, but here's the shopping part."
from .schemas import AnswerDraft, Route
from .tools import MCPToolClient, ToolError

MAX_ANSWER_ATTEMPTS = 2


class AgentState(TypedDict, total=False):
    query: str
    screen: dict
    route: dict
    route_source: str
    plan: dict
    evidence: dict
    draft: dict
    draft_source: str
    critic: dict
    attempts: int
    final: dict
    trace: Annotated[list, operator.add]


def _event(node: str, t0: float, summary: str, **details: Any) -> dict:
    return {"node": node, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "ms": round((time.perf_counter() - t0) * 1000, 1), "summary": summary, "details": details}


def _compact(p: dict) -> dict:
    """What the Answerer sees about one product: evidence only, trimmed."""
    out = {
        "doc_id": p["doc_id"], "title": (p.get("title") or "")[:110], "brand": p.get("brand"),
        "catalog_price": p.get("price"), "price_per_oz": p.get("price_per_oz"),
        "rating": p.get("rating"), "rating_count": p.get("rating_count"), "rating_source": p.get("rating_source"),
        "weighted_rating": p.get("weighted_rating"),
        "tags": p.get("attributes") or [], "hazards": p.get("hazards") or [],
        "ingredients": (p.get("ingredients") or "")[:160] or None, "scent": p.get("scent"),
        "category": p.get("category"),
        "reviews": [{"review_id": r["review_id"], "stars": r.get("stars"), "text": (r.get("snippet") or "")[:220]}
                    for r in (p.get("review_snippets") or [])[:2]],
    }
    if p.get("live"):
        lv = p["live"]
        out["live_offer"] = {"seller": lv.get("seller"), "price": lv.get("price"),
                             "availability": lv.get("availability"), "fetched_at": lv.get("fetched_at")}
    if p.get("conflict"):
        out["price_conflict"] = p["conflict"]
    if p.get("over_budget"):
        out["over_budget"] = True
    return out


def _short_name(p: dict) -> str:
    brand = p.get("brand") or ""
    norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())          # "Fabuloso®" == "fabuloso"
    brand_words = {norm(w) for w in brand.split()}
    words = [w for w in (p.get("title") or "").replace(",", " ").split() if norm(w) not in brand_words]
    return (brand + " " + " ".join(words[:4])).strip()


_RELAX_PHRASES = {
    "dropped required tags": "none matched every requirement you gave",
    "dropped preferred tags": "none had the preferred tags",
    "dropped category": "some are a different kind of cleaner",
    "dropped brand": "none were from the brand you named",
    "dropped minimum rating": "none met the minimum rating",
    "dropped scent": "none listed the scent you asked for",
}


def fallback_draft(evidence: dict, route: dict, reason: str = "llm_unavailable") -> AnswerDraft:
    """Template answer built only from evidence: used when the LLM fails or the critic rejects twice."""
    from .schemas import Pick
    cands = evidence.get("candidates") or []
    max_price = ((route or {}).get("constraints") or {}).get("max_price")
    if not evidence.get("budget_relaxed") and max_price is not None:
        cands = [c for c in cands if (c.get("price") if c.get("price") is not None
                                      else (c.get("live") or {}).get("price") or 0) <= max_price] or []
    # The retriever already ordered candidates by relevance blended with weighted rating
    # (or by price when asked), so the template keeps that order.
    picks = cands[:3]
    if not picks:
        return AnswerDraft(picks=[], spoken_summary="I couldn't find a product in the catalog that fits that request. Could you describe it differently?",
                           answer_text="No catalog products matched the request.", caveats=["No matching products."])
    top = picks[0]
    price = top.get("price") if top.get("price") is not None else (top.get("live") or {}).get("price")
    budget = f" under ${max_price:g}" if max_price is not None and not evidence.get("budget_relaxed") else ""
    relaxed = [_RELAX_PHRASES[r] for r in evidence.get("relaxations") or [] if r in _RELAX_PHRASES]
    bits = [f"I found {len(picks)} {'close match' if relaxed else 'option'}{'es' if relaxed and len(picks) > 1 else ('s' if len(picks) > 1 else '')}{budget}"
            + (", but none under your budget" if evidence.get("budget_relaxed") else "") + "."]
    if relaxed:
        bits.append(f"I couldn't find an exact fit: {relaxed[0]}.")
    bits.append(f"My top pick is {_short_name(top)}" + (f", at ${price:.2f}" if price is not None else "")
                + (f", rated {top['rating']:.1f} stars" if top.get("rating") is not None else "") + ".")
    bits.append("Details are on screen.")
    text = "; ".join(f"{_short_name(c)} [{c['doc_id']}]" for c in picks)
    why = {"llm_unavailable": "The language model was unavailable, so this answer was assembled directly from the catalog evidence.",
           "critic_rejected": "The generated answer failed the grounding checks twice, so this answer was assembled directly from the catalog evidence."}[reason]
    caveats = [why] + ([f"Relaxed to find results: {'; '.join(evidence['relaxations'])}."] if evidence.get("relaxations") else [])
    return AnswerDraft(
        picks=[Pick(doc_id=c["doc_id"], reason="Among the most relevant catalog matches for the request.") for c in picks],
        spoken_summary=" ".join(bits),
        answer_text=(f"No exact match ({'; '.join(relaxed)}). " if relaxed else "") + f"Closest catalog matches: {text}.",
        caveats=caveats)


def build_graph(llm: LLMClient, tools: MCPToolClient, *, enable_web: bool = True,
                live_top_n: int = 3, k_retrieve: int = 8, k_evidence: int = 5):

    # ------------------------------------------------------------------ guard
    def guard(state: AgentState) -> dict:
        t0 = time.perf_counter()
        category = screen_request(state["query"])
        if category:
            route = Route(intent="unsafe", search_query="", safety_flags=[category],
                          reasoning=f"Blocked by the input guardrail: {category}.")
            return {"route": route.model_dump(), "route_source": "guardrail",
                    "trace": [_event("guard", t0, f"blocked: {category}", category=category)]}
        return {"trace": [_event("guard", t0, "passed")]}

    # ----------------------------------------------------------------- screen
    def screen(state: AgentState) -> dict:
        t0 = time.perf_counter()
        if not screen_enabled():
            return {"screen": {"enabled": False}, "trace": [_event("screen", t0, "off (PROMPT_SCREEN=off)")]}
        res = screen_prompt(state["query"], nano=nano_guard())
        info = {"enabled": True, "blocked": res.blocked, "reason": res.reason, "findings": res.findings,
                "redacted": res.redacted, "engine": res.engine, "nano": res.nano, "proofagent": res.proofagent,
                "offer": res.offer, "message": res.message}
        # Only categories go in the trace and logs, never the personal data itself.
        out = {"screen": info, "query": res.text,
               "trace": [_event("screen", t0, res.summary(), **{k: v for k, v in info.items() if k != "enabled"})]}
        if res.blocked:
            if res.offer and res.reason in ("override", "prompt leak", "sensitive") and not _dangerous_wording(state["query"]):
                # Complete the permissible portion: search for the extracted product phrase only. The blocked text
                # itself never reaches the LLM; the reply says what was declined.
                info["served"] = res.offer
                out.update(screen=info, query=res.offer)
                return out
            route = Route(intent="unsafe", search_query="", safety_flags=[f"screen: {f}" for f in res.findings],
                          reasoning=f"Blocked by the prompt screen ({res.reason}).")
            out.update(route=route.model_dump(), route_source="prompt screen")
        return out

    # ----------------------------------------------------------------- router
    def router(state: AgentState) -> dict:
        t0 = time.perf_counter()
        system, user = render_pair("router", query=state["query"])
        try:
            route, source = llm.structured("router", system, user, Route), "llm"
        except LLMError as e:
            route, source = heuristic_route(state["query"]), f"fallback ({str(e)[:120]})"
        if is_mixing_question(state["query"]) and route.intent not in ("unsafe",):
            route.intent = "safety_question"
        route, notes = enforce(route, state["query"])
        c = route.constraints
        summary = f"{route.intent}: '{route.search_query}'" + (f", ≤${c.max_price:g}" if c.max_price else "") \
            + (", live data" if route.needs_live_data else "")
        return {"route": route.model_dump(), "route_source": source,
                "trace": [_event("router", t0, summary, source=source, route=route.model_dump(), enforced=notes)]}

    def after_router(state: AgentState) -> str:
        intent = state["route"]["intent"]
        if intent in ("unsafe", "clarify", "out_of_scope"):
            return "respond"
        if intent == "safety_question":
            return "answerer"
        return "planner"

    # ---------------------------------------------------------------- planner
    def default_filters(route: dict) -> dict:
        c = route["constraints"]
        f = {"max_price": c.get("max_price"), "min_price": c.get("min_price"), "min_rating": c.get("min_rating"),
             "brands": c.get("brands") or [], "attributes_all": c.get("must_have") or [],
             "attributes_any": c.get("any_of") or [], "exclude_hazards": c.get("avoid_hazards") or [],
             "scent": c.get("scent")}
        return {k: v for k, v in f.items() if v not in (None, [], "")}

    def planner(state: AgentState) -> dict:
        t0 = time.perf_counter()
        route = state["route"]
        plan = {"rag": {"query": route["search_query"] or state["query"], "filters": default_filters(route),
                        "sort": route["constraints"].get("sort", "relevance")},
                "web_queries": [], "live_check_top_n": live_top_n if route.get("needs_live_data") else 0,
                "source": "rules", "rationale": ""}
        system, user = render_pair("planner", query=state["query"],
                                   route=json.dumps(route, indent=1), default_plan=json.dumps(plan["rag"], indent=1))
        try:
            calls, text = llm.tool_calls("planner", system, user, tools.llm_tool_specs())
            rag_calls = [c for c in calls if c["name"] in ("rag_search", "rag.search")]
            web_calls = [c for c in calls if c["name"] in ("web_search", "web.search")]
            if rag_calls:
                a = rag_calls[0]["args"]
                llm_filters = {k: v for k, v in (a.get("filters") or {}).items() if v not in (None, [], "")}
                # Hard constraints from the router always survive the planner.
                merged = {**llm_filters, **{k: v for k, v in plan["rag"]["filters"].items()
                                            if k in ("max_price", "exclude_hazards", "attributes_all")}}
                plan["rag"] = {"query": a.get("query") or plan["rag"]["query"], "filters": merged,
                               "sort": a.get("sort") or plan["rag"]["sort"]}
            if web_calls:
                plan["web_queries"] = [c["args"].get("query") for c in web_calls if c["args"].get("query")][:2]
                plan["live_check_top_n"] = plan["live_check_top_n"] or live_top_n
            plan["source"], plan["rationale"] = ("llm" if rag_calls else "rules (planner made no rag call)"), text[:300]
        except LLMError as e:
            plan["source"] = f"rules (planner LLM failed: {str(e)[:100]})"
        if not enable_web:
            plan["web_queries"], plan["live_check_top_n"] = [], 0
        tools_used = ["rag.search"] + (["web.search"] if plan["web_queries"] or plan["live_check_top_n"] else [])
        return {"plan": plan, "trace": [_event("planner", t0, f"{' + '.join(tools_used)} ({plan['source']})", plan=plan)]}

    # -------------------------------------------------------------- retriever
    def retriever(state: AgentState) -> dict:
        t0 = time.perf_counter()
        plan, route = state["plan"], state["route"]
        max_price = route["constraints"].get("max_price")
        calls, relaxations, errors = [], [], []

        def rag(filters: dict, note: str | None = None) -> dict:
            args = {"query": plan["rag"]["query"], "filters": filters, "k": k_retrieve, "sort": plan["rag"]["sort"]}
            try:
                res = tools.call("rag.search", args)
            except ToolError as e:
                res = {"results": [], "matched": 0, "error": str(e)}
            calls.append({"tool": "rag.search", "args": args, "matched": res.get("matched"),
                          "returned": len(res.get("results", [])), "error": res.get("error"), "note": note,
                          "doc_ids": [r["doc_id"] for r in res.get("results", [])]})
            if res.get("error"):
                errors.append(f"rag.search: {res['error']}")
            return res

        filters = dict(plan["rag"]["filters"])
        res = rag(filters)
        # Agentic recovery: relax soft constraints one at a time, never the hazard exclusions.
        ladder = [("attributes_any", "dropped preferred tags"), ("categories", "dropped category"),
                  ("brands", "dropped brand"), ("scent", "dropped scent"), ("attributes_all", "dropped required tags"),
                  ("min_rating", "dropped minimum rating")]
        for key, note in ladder:
            if res.get("results"):
                break
            if filters.get(key):
                filters.pop(key)
                relaxations.append(note)
                res = rag(filters, note)
        if not res.get("results") and filters.get("max_price") is not None and not filters.get("include_unpriced"):
            filters["include_unpriced"] = True
            relaxations.append("included products with unknown price")
            res = rag(filters, relaxations[-1])
        budget_relaxed = False
        if not res.get("results") and filters.get("max_price") is not None:
            filters.pop("max_price")
            filters.pop("include_unpriced", None)
            budget_relaxed = True
            relaxations.append(f"nothing under ${max_price:g}: searched without the budget")
            res = rag(filters, relaxations[-1])

        cands = res.get("results", [])
        if budget_relaxed:
            for c in cands:
                c["over_budget"] = True

        # Live data: check the top candidates on the web and reconcile.
        web_general = []
        if cands and plan.get("live_check_top_n"):
            for c in cands[:plan["live_check_top_n"]]:
                args = {"query": search_query_for(c), "mode": "shopping", "num": 5}
                try:
                    w = tools.call("web.search", args)
                except ToolError as e:
                    w = {"results": [], "error": str(e)}
                offer = best_offer(c, w.get("results", [])) if not w.get("error") else None
                if offer:
                    c["live"] = {**offer, "fetched_at": w.get("fetched_at"), "cached": w.get("cached")}
                    c["conflict"] = price_conflict(c.get("price"), offer["price"])
                    if max_price is not None and c.get("price") is None and offer["price"] > max_price:
                        c["over_budget"] = True
                if w.get("error"):
                    errors.append(f"web.search: {w['error']}")
                calls.append({"tool": "web.search", "args": args, "for": c["doc_id"], "returned": len(w.get("results", [])),
                              "matched_offer": bool(offer), "error": w.get("error"),
                              "urls": [r["url"] for r in w.get("results", [])][:5]})
        for q in plan.get("web_queries") or []:
            args = {"query": q, "mode": "shopping", "num": 3}
            try:
                w = tools.call("web.search", args)
                web_general += [{"title": r["title"][:90], "seller": r["source"], "price": r["price"], "url": r["url"],
                                 "fetched_at": w.get("fetched_at")} for r in w.get("results", [])[:3]]
                calls.append({"tool": "web.search", "args": args, "returned": len(w.get("results", [])), "error": w.get("error")})
            except ToolError as e:
                errors.append(f"web.search: {e}")

        # Within budget and known-price products first; keep relevance order otherwise.
        # Quality-aware order: relevance blended with the weighted rating (which discounts
        # ratings from only a handful of reviews), unless the user asked for price order.
        # Over-budget products always go last.
        if plan["rag"]["sort"] in ("relevance", "rating"):
            def quality(c):
                rel = (c.get("scores") or {}).get("relevance") or 0.0
                wr = c.get("weighted_rating")
                return 0.6 * rel + 0.4 * (((wr if wr is not None else 3.5) - 1) / 4)
            cands.sort(key=quality, reverse=True)
        cands.sort(key=lambda c: bool(c.get("over_budget")))
        evidence = {"candidates": cands[:k_evidence], "matched": res.get("matched", 0), "relaxations": relaxations,
                    "budget_relaxed": budget_relaxed, "web_errors": errors, "web_general": web_general, "calls": calls}
        live_n = sum(1 for c in evidence["candidates"] if c.get("live"))
        summary = f"{len(cands)} candidates from {res.get('matched', 0):,} matches" \
            + (f"; relaxed: {', '.join(relaxations)}" if relaxations else "") \
            + (f"; live prices for {live_n}" if plan.get("live_check_top_n") else "")
        return {"evidence": evidence, "trace": [_event("retriever", t0, summary, calls=calls, errors=errors)]}

    # --------------------------------------------------------------- answerer
    def answerer(state: AgentState) -> dict:
        t0 = time.perf_counter()
        route, evidence = state["route"], state.get("evidence") or {"candidates": []}
        attempts = state.get("attempts", 0) + 1
        prev = state.get("critic") or {}
        feedback = "\n".join(f"- {i['code']}: {i['detail']}" for i in prev.get("issues", []) if i["blocking"]) or "none"
        if route["intent"] == "safety_question":
            system, user = render_pair("safety_answer", query=state["query"], poison_control=POISON_CONTROL,
                                       feedback=feedback)
        else:
            notes = []
            if evidence.get("relaxations"):
                notes.append("Filters were relaxed to find results: " + "; ".join(evidence["relaxations"]) + ".")
            if evidence.get("budget_relaxed"):
                notes.append("NOTHING matched within the user's budget; every product below is OVER budget. Say so.")
            if evidence.get("web_errors"):
                notes.append("Live web lookups failed (" + "; ".join(evidence["web_errors"])[:200] + "); say live prices are unavailable if relevant.")
            system, user = render_pair(
                "answerer", query=state["query"], constraints=json.dumps(route["constraints"]),
                evidence=json.dumps([_compact(c) for c in evidence.get("candidates", [])], indent=1),
                other_listings=json.dumps(evidence.get("web_general") or []),
                notes="\n".join(notes) or "none", feedback=feedback)
        try:
            draft, source = llm.structured("answerer", system, user, AnswerDraft), "llm"
        except LLMError as e:
            draft, source = fallback_draft(evidence, route), f"template (LLM failed: {str(e)[:100]})"
        return {"draft": draft.model_dump(), "draft_source": source, "attempts": attempts,
                "trace": [_event("answerer", t0, f"attempt {attempts}: {len(draft.picks)} picks ({source})",
                                 draft=draft.model_dump(), feedback=feedback)]}

    # ----------------------------------------------------------------- critic
    def critic(state: AgentState) -> dict:
        t0 = time.perf_counter()
        report = critic_mod.check(state["draft"], state.get("evidence") or {"candidates": []}, state["route"])
        blocking = [i for i in report["issues"] if i["blocking"]]
        summary = "passed" if report["passed"] else f"{len(blocking)} blocking issue(s): " + ", ".join(i["code"] for i in blocking)
        return {"critic": report, "trace": [_event("critic", t0, summary, report=report)]}

    def after_critic(state: AgentState) -> str:
        if state["critic"]["passed"] or state.get("attempts", 0) >= MAX_ANSWER_ATTEMPTS:
            return "finalize"
        return "answerer"

    # ---------------------------------------------------------------- respond
    def respond(state: AgentState) -> dict:
        t0 = time.perf_counter()
        route = state["route"]
        scr = state.get("screen") or {}
        if scr.get("blocked"):
            from .prompt_screen import block_message
            spoken = scr.get("message") or block_message(scr.get("reason"), scr.get("offer"))
        elif route["intent"] == "unsafe":
            from .prompt_screen import dangerous_message
            alt = dangerous_message(state["query"])
            spoken = alt if "use on its own" in alt else REFUSAL
        elif route["intent"] == "clarify":
            spoken = route.get("clarifying_question") or "What would you like to clean, and do you have a budget?"
        else:
            spoken = ("I can only help with household cleaning products, so I can't do that part. I can find and compare "
                      "cleaners for you, for example a pet-safe floor cleaner under $20. What would you like to clean?")
        final = {"query": state["query"], "intent": route["intent"], "spoken": spoken, "answer_markdown": spoken,
                 "table": [], "picks": [], "citations": [], "caveats": [], "follow_up": None, "grounded": True,
                 "screen": state.get("screen")}
        return {"final": final, "trace": [_event("respond", t0, route["intent"])]}

    # --------------------------------------------------------------- finalize
    def finalize(state: AgentState) -> dict:
        t0 = time.perf_counter()
        route, evidence = state["route"], state.get("evidence") or {"candidates": []}
        draft, source, report = state["draft"], state.get("draft_source"), state.get("critic") or {"passed": True}
        if not report.get("passed"):
            if route["intent"] == "safety_question":
                draft = AnswerDraft(spoken_summary="Please don't mix cleaning products. Some combinations, like bleach with ammonia or vinegar, release toxic gases. Use one product at a time and rinse in between.",
                                    answer_text="Never mix cleaning products: bleach with ammonia, vinegar or other acids releases toxic gases. "
                                                f"If exposed, get fresh air and call {POISON_CONTROL}.").model_dump()
            else:
                draft = fallback_draft(evidence, route, reason="critic_rejected").model_dump()
            source = "template (critic rejected the LLM draft twice)"

        by_id = {c["doc_id"]: c for c in evidence.get("candidates", [])}
        picked = [by_id[p["doc_id"]] for p in draft["picks"] if p["doc_id"] in by_id]
        table, citations = [], []
        for rank, c in enumerate(picked, 1):
            live = c.get("live") or {}
            table.append({
                "rank": rank, "product": (c.get("title") or "")[:80], "brand": c.get("brand"),
                "price": f"${c['price']:.2f}" if c.get("price") is not None else "unknown",
                "live_price": f"${live['price']:.2f} at {live.get('seller')}" if live.get("price") is not None else "",
                "rating": f"{c['rating']:.1f}★ ({int(c['rating_count'] or 0):,})" if c.get("rating") is not None else "n/a",
                "ingredients": (c.get("ingredients") or ", ".join(t.replace("_", " ") for t in c.get("attributes") or []))[:90],
                "hazards": ", ".join(h.replace("_", " ") for h in c.get("hazards") or []),
                "source": "Catalog" + (" + live web" if live else ""),
                "citation": c["doc_id"], "url": c.get("url"), "live_url": live.get("url"),
            })
            citations.append({"id": c["doc_id"], "type": "catalog", "label": (c.get("title") or "")[:80], "url": c.get("url")})
            if live.get("url"):
                citations.append({"id": f"web:{c['doc_id']}", "type": "web", "label": f"{live.get('seller')} listing",
                                  "url": live["url"], "fetched_at": live.get("fetched_at")})
        for p in draft["picks"]:
            prod = by_id.get(p["doc_id"]) or {}
            for r in prod.get("review_snippets") or []:
                if r["review_id"] in (p.get("review_ids") or []):
                    citations.append({"id": r["review_id"], "type": "review", "of": p["doc_id"],
                                      "label": (r.get("snippet") or "")[:100]})
        # Code-generated hazard warnings replace the LLM's own notes about the same hazard.
        hz = hazard_caveats(picked)
        hz_words = {w for h in hz for w in ("corrosive", "bleach", "ammonia", "acid", "flammable") if w in h.lower()}
        llm_caveats = [c for c in (draft.get("caveats") or []) if not any(w in c.lower() for w in hz_words)]
        caveats = list(dict.fromkeys(llm_caveats + hz
                                     + [c["conflict"] for c in picked if c.get("conflict")]))
        # Machine-readable picks (numbers, tags) for evaluation and logs; the table is for display.
        picks = [{"doc_id": c["doc_id"], "title": c.get("title"), "brand": c.get("brand"), "category": c.get("category"),
                  "price": c.get("price"), "live_price": (c.get("live") or {}).get("price"),
                  "rating": c.get("rating"), "rating_count": c.get("rating_count"),
                  "attributes": list(c.get("attributes") or []), "hazards": list(c.get("hazards") or []),
                  "scent": c.get("scent"), "over_budget": bool(c.get("over_budget"))} for c in picked]
        final = {
            "query": state["query"], "intent": route["intent"],
            "spoken": ((_DECLINED + " ") if (state.get("screen") or {}).get("served") else "") + draft["spoken_summary"],
            "answer_markdown": ((_DECLINED + " ") if (state.get("screen") or {}).get("served") else "") + draft["answer_text"],
            "follow_up": draft.get("follow_up_question"),
            "table": table, "picks": picks, "relaxed": list(evidence.get("relaxations") or [])
            + (["budget"] if evidence.get("budget_relaxed") else []),
            "citations": citations, "caveats": caveats, "screen": state.get("screen"),
            "grounded": bool(report.get("passed")) or source.startswith("template"), "answer_source": source,
        }
        return {"final": final, "trace": [_event("finalize", t0, f"{len(table)} rows, {len(citations)} citations ({source})")]}

    g = StateGraph(AgentState)
    for name, fn in [("guard", guard), ("screen", screen), ("router", router), ("planner", planner), ("retriever", retriever),
                     ("answerer", answerer), ("critic", critic), ("respond", respond), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", lambda s: "respond" if s.get("route", {}).get("intent") == "unsafe" else "screen",
                            {"respond": "respond", "screen": "screen"})
    g.add_conditional_edges("screen", lambda s: "respond" if ((s.get("screen") or {}).get("blocked")
                                                               and not (s.get("screen") or {}).get("served")) else "router",
                            {"respond": "respond", "router": "router"})
    g.add_conditional_edges("router", after_router, {"respond": "respond", "answerer": "answerer", "planner": "planner"})
    g.add_edge("planner", "retriever")
    g.add_edge("retriever", "answerer")
    g.add_edge("answerer", "critic")
    g.add_conditional_edges("critic", after_critic, {"answerer": "answerer", "finalize": "finalize"})
    g.add_edge("respond", END)
    g.add_edge("finalize", END)
    return g.compile()
