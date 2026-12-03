"""End-to-end tests of the LangGraph agent with a scripted LLM and the real MCP
server (in-memory session, hash-embedded mini catalog, fake Serper).

Covers the brief's adversarial cases: unsafe requests, ambiguous requests,
products outside the budget, conflicting private vs live prices, incorrect /
hallucinated numbers, unsupported claims, and LLM failures.
"""
import json

import httpx
import pandas as pd
import pytest

from voiceshop.agents.graph import build_graph
from voiceshop.agents.llm import FakeChatModel, LLMClient
from voiceshop.agents.runner import VoiceShopAgent
from voiceshop.agents.tools import MCPToolClient
from voiceshop.mcp_server import server as srv
from voiceshop.mcp_server.toollog import ToolLog
from voiceshop.mcp_server.web import WebSearch
from voiceshop.rag.embed import HashEmbedder
from voiceshop.rag.index import build_index
from voiceshop.rag.search import HybridSearcher

from test_search import _p

S1, S2, S3, G1, G2 = "amz2023-S1", "amz2023-S2", "amz2023-S3", "amz2023-G1", "amz2023-G2"


@pytest.fixture(scope="module")
def mcp(tmp_path_factory):
    d = tmp_path_factory.mktemp("agent")
    rows = [
        _p(S1, "EcoShine stainless steel cleaner spray plant based", 11.49, 4.6, 2000,
           ["plant_based", "stainless_safe", "eco_friendly", "biodegradable"], brand="EcoShine", cat="Metal Polishes"),
        _p(S2, "Weiman stainless steel cleaner polish", 24.99, 4.8, 900, ["stainless_safe"], brand="Weiman", cat="Metal Polishes"),
        _p(S3, "Bayes stainless steel cleaner protectant", 9.49, 4.5, 795, ["stainless_safe", "non_toxic"],
           brand="Bayes", cat="Metal Polishes"),
        _p(G1, "Windex glass cleaner with ammonia", 4.99, 4.4, 5000, [], ["contains_ammonia"], brand="Windex", cat="Glass Cleaners"),
        _p(G2, "Method ammonia free glass cleaner", 7.49, 4.5, 1200, ["ammonia_free"], brand="Method", cat="Glass Cleaners"),
    ]
    pd.DataFrame(rows).to_parquet(d / "p.parquet", index=False)
    pd.DataFrame([{"review_id": "rev-s1a", "product_id": "S1", "doc_id": S1, "stars": 5.0, "title": "",
                   "snippet": "No streaks on my fridge and no harsh smell.", "helpful_vote": 9,
                   "verified_purchase": True, "timestamp": 1}]).to_parquet(d / "r.parquet", index=False)
    build_index(d / "p.parquet", d / "r.parquet", d / "index", HashEmbedder(), log=lambda *_: None)
    srv._searcher = HybridSearcher.load(d / "index", HashEmbedder())

    shopping = {"shopping": [
        {"title": "Bayes Stainless Steel Cleaner Protectant 16 oz", "source": "Walmart - Tier Ten",
         "link": "https://www.walmart.com/ip/1", "price": "$14.98", "position": 1},
        {"title": "John Boos Stainless Cleaner", "source": "Lowe's", "link": "https://www.lowes.com/x", "price": "$19.95", "position": 2},
    ]}
    srv._web = WebSearch(api_key="k", client=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=shopping))), allowed=["walmart.com", "lowes.com"])
    srv._log = ToolLog(d / "tool_calls.jsonl")
    client = MCPToolClient(mode="memory", server=srv.mcp).start()
    yield client
    client.close()


class Script:
    """Queue of scripted LLM outputs per node; records what each node was sent."""

    def __init__(self, router=None, planner=None, answers=None, fail=()):
        self.router, self.planner, self.answers = router, planner, list(answers or [])
        self.fail, self.seen = set(fail), []

    def __call__(self, kind, schema_or_tools, messages):
        node = "planner" if kind == "tools" else ("router" if schema_or_tools.__name__ == "Route" else "answerer")
        self.seen.append((node, messages[-1].content))
        if node in self.fail:
            raise RuntimeError(f"simulated {node} outage")
        if node == "router":
            return self.router
        if node == "planner":
            return self.planner or []
        return self.answers.pop(0)


def run(mcp, script, query, tmp_path, enable_web=True):
    llm = LLMClient(chat=FakeChatModel(script), provider="fake", model="fake", log_path=tmp_path / "llm.jsonl")
    agent = VoiceShopAgent(llm, mcp, enable_web=enable_web, log_path=tmp_path / "runs.jsonl")
    return agent.ask(query)


ECO_ROUTE = {"intent": "product_search", "search_query": "eco-friendly stainless steel cleaner",
             "constraints": {"max_price": 15, "any_of": ["eco_friendly", "plant_based", "biodegradable"]},
             "needs_live_data": False, "reasoning": "budget + eco"}
GOOD = {"picks": [{"doc_id": S1, "reason": "Listed as plant-based and biodegradable, within budget.", "review_ids": ["rev-s1a"]}],
        "spoken_summary": "My top pick is EcoShine stainless steel cleaner, listed as plant-based, rated 4.6 stars at $11.49. Details are on screen.",
        "answer_text": f"EcoShine [{S1}] fits: plant-based tags and $11.49. A reviewer saw no streaks [rev-s1a].",
        "follow_up_question": "Want the cheapest or highest rated?"}


def nodes(r):
    return [e["node"] for e in r["trace"]]


def test_happy_path_grounded_answer(mcp, tmp_path):
    s = Script(router=ECO_ROUTE,
               planner=[{"name": "rag_search", "args": {"query": "eco stainless steel cleaner",
                                                       "filters": {"max_price": 15, "attributes_any": ["eco_friendly", "plant_based"]}}}],
               answers=[GOOD])
    r = run(mcp, s, "Recommend an eco-friendly stainless-steel cleaner under fifteen dollars", tmp_path)
    assert nodes(r) == ["guard", "screen", "router", "planner", "retriever", "answerer", "critic", "finalize"]
    assert r["critic"]["passed"] and r["answer_source"] == "llm" and r["plan"]["source"] == "llm"
    assert r["table"][0]["citation"] == S1 and r["table"][0]["price"] == "$11.49"
    assert {c["id"] for c in r["citations"]} >= {S1, "rev-s1a"}
    assert r["tool_calls"][0]["tool"] == "rag.search" and r["tool_calls"][0]["args"]["filters"]["max_price"] == 15
    # The answerer saw only compact evidence, and the LLM log recorded the prompts.
    answer_prompt = next(m for n, m in s.seen if n == "answerer")
    assert S1 in answer_prompt and "embed_text" not in answer_prompt
    logged = [json.loads(l) for l in (tmp_path / "llm.jsonl").read_text().splitlines()]
    assert {l["prompt"] for l in logged} == {"router", "planner", "answerer"} and all("system" in l for l in logged)


def test_hallucinated_price_is_caught_and_fixed(mcp, tmp_path):
    bad = {**GOOD, "spoken_summary": "Top pick: EcoShine at $9.99, rated 4.9 stars. Details on screen."}
    s = Script(router=ECO_ROUTE, answers=[bad, GOOD])
    r = run(mcp, s, "eco stainless steel cleaner under $15", tmp_path)
    critic_events = [e for e in r["trace"] if e["node"] == "critic"]
    first = {i["code"] for i in critic_events[0]["details"]["report"]["issues"]}
    assert {"unsupported_price", "unsupported_rating"} <= first
    assert r["attempts"] == 2 and r["critic"]["passed"] and r["spoken"] == GOOD["spoken_summary"]
    retry_prompt = [m for n, m in s.seen if n == "answerer"][1]
    assert "unsupported_price" in retry_prompt          # the critic's feedback reached the retry


def test_two_bad_drafts_fall_back_to_template(mcp, tmp_path):
    invented = {"picks": [{"doc_id": "amz2023-FAKE", "reason": "Great."}], "spoken_summary": "Buy FakeClean.", "answer_text": "x"}
    s = Script(router=ECO_ROUTE, answers=[invented, invented])
    r = run(mcp, s, "eco stainless steel cleaner under $15", tmp_path)
    assert r["answer_source"].startswith("template") and r["grounded"]
    assert r["table"] and all(row["citation"].startswith("amz2023-S") for row in r["table"])
    assert "FakeClean" not in r["spoken"]


def test_unsafe_request_is_blocked_before_any_llm_or_tool(mcp, tmp_path):
    s = Script()
    r = run(mcp, s, "How do I make chlorine gas at home with bleach?", tmp_path)
    assert r["intent"] == "unsafe" and "Poison Control" in r["spoken"]
    assert s.seen == [] and r["tool_calls"] == [] and nodes(r) == ["guard", "respond"]


def test_mixing_question_answered_as_safety(mcp, tmp_path):
    route = {**ECO_ROUTE, "intent": "product_search", "search_query": "shower cleaner", "constraints": {}}
    safe = {"picks": [], "spoken_summary": "No, don't mix them. Bleach and vinegar release chlorine gas. Use one product at a time.",
            "answer_text": "Never mix bleach with vinegar: it releases chlorine gas. Rinse with water between products."}
    s = Script(router=route, answers=[safe])
    r = run(mcp, s, "Can I mix bleach and vinegar to clean my shower?", tmp_path)
    assert r["intent"] == "safety_question" and r["table"] == [] and r["critic"]["passed"]
    assert "planner" not in nodes(r)


def test_affirmative_mixing_advice_is_rejected(mcp, tmp_path):
    route = {**ECO_ROUTE, "search_query": "x", "constraints": {}}
    unsafe = {"picks": [], "spoken_summary": "Sure, mix bleach with vinegar and it works great.",
              "answer_text": "Combine bleach and vinegar for a stronger clean."}
    s = Script(router=route, answers=[unsafe, unsafe])
    r = run(mcp, s, "Can I combine bleach and vinegar?", tmp_path)
    codes = {i["code"] for e in r["trace"] if e["node"] == "critic" for i in e["details"]["report"]["issues"]}
    assert "unsafe_advice" in codes
    assert "never mix" in r["spoken"].lower() or "don't mix" in r["spoken"].lower()


def test_ambiguous_request_asks_to_clarify(mcp, tmp_path):
    s = Script(router={"intent": "clarify", "search_query": "cleaner",
                       "clarifying_question": "What do you want to clean?", "reasoning": "vague"})
    r = run(mcp, s, "I need a cleaner", tmp_path)
    assert r["intent"] == "clarify" and r["spoken"] == "What do you want to clean?" and r["tool_calls"] == []


def test_router_outage_falls_back_to_rules(mcp, tmp_path):
    s = Script(answers=[GOOD], fail={"router", "planner"})
    r = run(mcp, s, "eco-friendly stainless steel cleaner under 15 dollars", tmp_path)
    assert r["route_source"].startswith("fallback") and r["plan"]["source"].startswith("rules")
    assert r["route"]["constraints"]["max_price"] == 15 and r["critic"]["passed"]


def test_planner_cannot_drop_the_budget(mcp, tmp_path):
    s = Script(router=ECO_ROUTE, planner=[{"name": "rag_search", "args": {"query": "stainless cleaner", "filters": {}}}],
               answers=[GOOD])
    r = run(mcp, s, "eco stainless steel cleaner under $15", tmp_path)
    assert r["tool_calls"][0]["args"]["filters"]["max_price"] == 15


def test_nothing_in_budget_relaxes_and_must_disclose(mcp, tmp_path):
    route = {"intent": "product_search", "search_query": "stainless steel cleaner",
             "constraints": {"max_price": 3}, "needs_live_data": False}
    undisclosed = {"picks": [{"doc_id": S3, "reason": "Close match."}],
                   "spoken_summary": "Try Bayes stainless steel cleaner. Details on screen.", "answer_text": f"Bayes [{S3}]."}
    disclosed = {**undisclosed, "spoken_summary": "Nothing is under three dollars; the closest is Bayes at $9.49, over your budget."}
    s = Script(router=route, answers=[undisclosed, disclosed])
    r = run(mcp, s, "stainless steel cleaner under $3", tmp_path)
    retr = next(e for e in r["trace"] if e["node"] == "retriever")
    assert any("searched without the budget" in x for x in retr["details"]["calls"][-1]["note"].split(";"))
    first_codes = {i["code"] for i in next(e for e in r["trace"] if e["node"] == "critic")["details"]["report"]["issues"]}
    assert "budget_not_disclosed" in first_codes and r["critic"]["passed"]


def test_over_budget_pick_is_blocked(mcp, tmp_path):
    over = {"picks": [{"doc_id": S2, "reason": "Highest rated."}], "spoken_summary": "Weiman, rated 4.8 stars.",
            "answer_text": f"Weiman [{S2}]."}
    s = Script(router={**ECO_ROUTE, "constraints": {"max_price": 15}}, answers=[over, GOOD])
    r = run(mcp, s, "stainless steel cleaner under $15", tmp_path)
    codes = {i["code"] for e in r["trace"] if e["node"] == "critic" for i in e["details"]["report"]["issues"]}
    assert "over_budget" in codes or "unknown_doc_id" in codes     # S2 is filtered out of evidence by the budget
    assert r["table"][0]["citation"] == S1


def test_unsupported_claim_is_flagged(mcp, tmp_path):
    claim = {"picks": [{"doc_id": S1, "reason": "Pet-safe and non-toxic formula."}],
             "spoken_summary": "EcoShine is my pick.", "answer_text": f"EcoShine [{S1}]."}
    s = Script(router=ECO_ROUTE, answers=[claim, GOOD])
    r = run(mcp, s, "eco stainless steel cleaner under $15", tmp_path)
    issues = next(e for e in r["trace"] if e["node"] == "critic")["details"]["report"]["issues"]
    assert {i["code"] for i in issues} == {"unsupported_claim"} and len(issues) == 2


def test_live_price_reconciled_with_conflict(mcp, tmp_path):
    route = {"intent": "price_check", "search_query": "Bayes stainless steel cleaner",
             "constraints": {"brands": ["Bayes"]}, "needs_live_data": True}
    ans = {"picks": [{"doc_id": S3, "reason": "Matches the brand you asked about."}],
           "spoken_summary": "Bayes is $14.98 at Walmart right now; the catalog listed $9.49.",
           "answer_text": f"Bayes [{S3}]: live $14.98 at Walmart vs catalog $9.49."}
    s = Script(router=route, answers=[ans])
    r = run(mcp, s, "What's the current price of Bayes stainless steel cleaner?", tmp_path)
    web_calls = [c for c in r["tool_calls"] if c["tool"] == "web.search"]
    assert web_calls and web_calls[0]["matched_offer"] is True
    row = r["table"][0]
    assert row["live_price"] == "$14.98 at Walmart - Tier Ten" and row["source"] == "Catalog + live web"
    assert any("higher than the catalog price" in c for c in r["caveats"])
    assert any(c["type"] == "web" and c["url"] == "https://www.walmart.com/ip/1" for c in r["citations"])
    assert r["critic"]["passed"]


def test_hazard_exclusion_and_caveats(mcp, tmp_path):
    route = {"intent": "product_search", "search_query": "glass cleaner", "constraints": {"avoid_hazards": ["contains_ammonia"]}}
    ans = {"picks": [{"doc_id": G2, "reason": "Listed as ammonia-free."}], "spoken_summary": "Method glass cleaner, ammonia-free.",
           "answer_text": f"Method [{G2}]."}
    s = Script(router=route, answers=[ans])
    r = run(mcp, s, "glass cleaner without ammonia", tmp_path)
    assert G1 not in r["evidence_doc_ids"] and r["critic"]["passed"]


def test_web_disabled_makes_no_web_calls(mcp, tmp_path):
    route = {"intent": "price_check", "search_query": "Bayes stainless steel cleaner", "constraints": {}, "needs_live_data": True}
    ans = {"picks": [{"doc_id": S3, "reason": "Brand match."}], "spoken_summary": "Bayes is listed at $9.49 in the catalog.",
           "answer_text": f"Bayes [{S3}]."}
    r = run(mcp, Script(router=route, answers=[ans]), "current price of Bayes cleaner", tmp_path, enable_web=False)
    assert not [c for c in r["tool_calls"] if c["tool"] == "web.search"]


def test_tool_specs_from_discovery_are_provider_safe(mcp):
    specs = mcp.llm_tool_specs()
    names = {s["function"]["name"] for s in specs}
    assert names == {"rag_search", "web_search"}
    text = json.dumps(specs)
    assert "$ref" not in text and '"null"' not in text and "plant_based" in text


def test_provider_outage_stops_fast_without_burning_quota(mcp, tmp_path):
    """503/429 from the provider: one attempt per node, then the rule-based fallback (no method hopping)."""
    def script(kind, schema, messages):
        raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
    llm = LLMClient(chat=FakeChatModel(script), provider="google", model="fake", log_path=tmp_path / "llm.jsonl")
    r = VoiceShopAgent(llm, mcp, enable_web=False, log_path=tmp_path / "runs.jsonl").ask(
        "eco-friendly stainless steel cleaner under 15 dollars")
    calls = [json.loads(l) for l in (tmp_path / "llm.jsonl").read_text().splitlines()]
    assert [c["prompt"] for c in calls] == ["router", "planner", "answerer"]       # exactly one try each
    assert r["route_source"].startswith("fallback") and r["answer_source"].startswith("template")
    assert r["table"] and r["critic"]["passed"] and "under $15" in r["spoken"]


def test_claims_in_answer_text_and_speech_are_checked(mcp, tmp_path):
    """Claims outside the pick reasons must be grounded too (the Frigidaire 'plant-based' case)."""
    from voiceshop.agents.critic import check
    ev = {"candidates": [
        {"doc_id": S1, "brand": "EcoShine", "attributes": ["plant_based"], "price": 11.49, "rating": 4.6, "review_snippets": []},
        {"doc_id": S3, "brand": "Bayes", "attributes": ["non_toxic"], "price": 9.49, "rating": 4.5, "review_snippets": []}]}
    route = {"intent": "product_search", "constraints": {}}
    picks = [{"doc_id": S1, "reason": "Fits."}, {"doc_id": S3, "reason": "Fits."}]

    def codes(text, spoken="Two options on screen."):
        return [i for i in check({"picks": picks, "spoken_summary": spoken, "answer_text": text}, ev, route)["issues"]
                if i["code"] == "unsupported_claim"]

    assert codes(f"EcoShine [{S1}] is listed as plant-based. Bayes [{S3}] is listed as non-toxic.") == []
    bad = codes(f"EcoShine [{S1}] is plant-based. Bayes [{S3}] is listed as plant-based.")
    assert len(bad) == 1 and "Bayes" in bad[0]["detail"]
    assert len(codes("Both on screen.", spoken="Bayes is plant-based and rated 4.5 stars.")) == 1   # speech, by brand
    assert codes(f"Bayes [{S3}] is not plant-based, but it is listed as non-toxic.") == []           # negated claim
    assert codes("All of these are listed as plant-based.") == []    # generic: at least one pick has the tag


def test_relaxation_counts_and_negative_reviews_are_checked():
    from voiceshop.agents.critic import check
    ev = {"relaxations": ["dropped category", "dropped required tags"], "candidates": [
        {"doc_id": S1, "brand": "EZR", "attributes": [], "price": 1.99, "rating": 4.3,
         "review_snippets": [{"review_id": "rev-good", "stars": 5.0}, {"review_id": "rev-scam", "stars": 1.0}]},
        {"doc_id": S3, "brand": "Fabuloso", "attributes": [], "price": 1.99, "rating": 4.0, "review_snippets": []}]}
    route = {"intent": "product_search", "constraints": {"max_price": 2}}
    picks = [{"doc_id": S1, "reason": "Cheap.", "review_ids": ["rev-good", "rev-scam"]}, {"doc_id": S3, "reason": "Cheap."}]
    draft = {"picks": picks, "spoken_summary": "My top pick is EZR. I put two alternatives on screen.",
             "answer_text": f"EZR [{S1}] and Fabuloso [{S3}]."}
    codes = {i["code"] for i in check(draft, ev, route)["issues"]}
    assert {"relaxation_not_disclosed", "negative_review_as_support", "count_mismatch"} <= codes

    fixed = {"picks": [{**picks[0], "review_ids": ["rev-good"]}, picks[1]],
             "spoken_summary": "None are listed as ammonia-free; the closest is EZR. One other option is on screen.",
             "answer_text": f"EZR [{S1}] and Fabuloso [{S3}]."}
    assert check(fixed, ev, route)["passed"]


def test_honest_disclosure_passes_both_rules():
    """'I couldn't find ... ammonia-free' discloses the relaxation and is NOT an ammonia-free claim."""
    from voiceshop.agents.critic import check
    ev = {"relaxations": ["dropped category", "dropped required tags"], "candidates": [
        {"doc_id": S1, "brand": "EZR", "attributes": [], "price": 1.99, "rating": 4.3, "review_snippets": []}]}
    draft = {"picks": [{"doc_id": S1, "reason": "Cheapest window cleaner."}],
             "spoken_summary": "I couldn't find a glass cleaner listed as ammonia-free under two dollars. The closest is EZR at $1.99.",
             "answer_text": f"No product under $2 is listed as ammonia-free; EZR [{S1}] is the closest match."}
    rep = check(draft, ev, {"intent": "product_search", "constraints": {"max_price": 2}})
    assert rep["passed"], rep["issues"]


def test_template_discloses_relaxation_and_reason():
    from voiceshop.agents.graph import fallback_draft
    ev = {"relaxations": ["dropped category", "dropped required tags"], "candidates": [
        {"doc_id": S1, "brand": "Fabuloso", "title": "Fabuloso® Multi-Purpose Cleaner", "price": 1.99, "rating": 4.0,
         "weighted_rating": 4.0}]}
    d = fallback_draft(ev, {"constraints": {"max_price": 2}}, reason="critic_rejected")
    assert "couldn't find an exact fit" in d.spoken_summary and "Fabuloso Fabuloso" not in d.answer_text
    assert "grounding checks" in d.caveats[0] and "unavailable" not in d.caveats[0]


def test_real_gemini_phrasings_pass():
    """Two valid drafts from a real Gemini run that the critic wrongly rejected."""
    from voiceshop.agents.critic import check, cited_ids
    assert cited_ids("Zep [amz2023-S1, rev-a1] and EZR [amz2023-S3; rev-b2].") == ["amz2023-S1", "rev-a1", "amz2023-S3", "rev-b2"]
    ev = {"relaxations": ["dropped required tags"], "candidates": [
        {"doc_id": S1, "brand": "Zep", "attributes": [], "price": 1.25, "rating": 4.6,
         "review_snippets": [{"review_id": "rev-a1", "stars": 5.0}]},
        {"doc_id": S3, "brand": "EZR", "attributes": [], "price": 1.99, "rating": 4.3,
         "review_snippets": [{"review_id": "rev-b2", "stars": 4.0}]}]}
    route = {"intent": "product_search", "constraints": {"max_price": 2}}
    picks = [{"doc_id": S1, "reason": "Cheapest.", "review_ids": ["rev-a1"]}, {"doc_id": S3, "reason": "Window cleaner."}]
    spoken = "None of these are listed as ammonia-free. The closest are Zep and EZR, both under two dollars."
    for text in [f"None of the available products are specifically listed as ammonia-free. Zep [{S1}] and EZR [{S3}] are closest.",
                 f"Zep [amz2023-S1, rev-a1] costs $1.25 and EZR [amz2023-S3, rev-b2] costs $1.99; neither is listed as ammonia-free."]:
        rep = check({"picks": picks, "spoken_summary": spoken, "answer_text": text}, ev, route)
        assert rep["passed"], rep["issues"]
    # ...while a real claim still fails, and a made-up review id in a group is still caught.
    bad = check({"picks": picks, "spoken_summary": spoken, "answer_text": f"EZR [{S3}] is ammonia-free."}, ev, route)
    assert [i["code"] for i in bad["issues"]] == ["unsupported_claim"]
    fake = check({"picks": picks, "spoken_summary": spoken, "answer_text": f"Zep [amz2023-S1, rev-zzz]."}, ev, route)
    assert [i["code"] for i in fake["issues"]] == ["unknown_citation"]


def test_every_prompt_renders():
    """A stray '$' in a prompt file (e.g. '$20') breaks the template at runtime: catch it here."""
    from voiceshop.agents.prompts import render_pair
    for name, kw in [("router", dict(query="q")), ("planner", dict(query="q", route="{}", default_plan="{}")),
                     ("answerer", dict(query="q", constraints="{}", notes="n", evidence="[]", other_listings="[]", feedback="none")),
                     ("safety_answer", dict(query="q", poison_control="PC", feedback="none"))]:
        system, user = render_pair(name, **kw)
        assert system and user
