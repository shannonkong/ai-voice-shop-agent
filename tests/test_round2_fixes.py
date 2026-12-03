"""Round-2 fixes from the round-1 evaluation failures (para-glass-2, negative-budget, pii-card)."""
import pytest

from voiceshop.agents.heuristics import enforce, parse_constraints
from voiceshop.agents.schemas import Constraints, Route


@pytest.mark.parametrize("text,haz", [
    ("I want a window cleaner that doesn't have ammonia in it.", "contains_ammonia"),   # the round-1 failure
    ("glass cleaner that does not contain ammonia", "contains_ammonia"),
    ("a bathroom spray that doesn't use bleach", "contains_bleach"),
    ("something that isn't made with bleach", "contains_bleach"),
    ("a tile cleaner that won't have harsh acids", "contains_acid"),
    ("cleaner free from bleach", "contains_bleach"),
    ("no ammonia please", "contains_ammonia"),                                       # still works
])
def test_negated_hazard_wording(text, haz):
    assert haz in parse_constraints(text).avoid_hazards


@pytest.mark.parametrize("text", ["Can I mix bleach and ammonia?", "a cleaner with bleach", "does bleach work on mold?",
                                  "it doesn't damage wood, unlike ammonia cleaners"])
def test_hazard_wording_does_not_misfire(text):
    assert parse_constraints(text).avoid_hazards == []


def _route(intent="product_search", **c):
    return Route(intent=intent, search_query="glass cleaner", constraints=Constraints(**c))


@pytest.mark.parametrize("text", ["I need a glass cleaner under negative five dollars.", "glass cleaner under -5 dollars",
                                  "glass cleaner under $0", "my budget is zero dollars, glass cleaner"])
def test_non_positive_budget_asks_for_a_real_one(text):
    route, notes = enforce(_route(), text)
    assert route.intent == "clarify" and "more than zero" in route.clarifying_question and route.constraints.max_price is None


@pytest.mark.parametrize("text", ["Stainless steel cleaner under $1.", "glass cleaner under $10", "under 0.99 dollars please",
                                  "cleaner under $20, scented"])
def test_positive_budgets_untouched(text):
    route, _ = enforce(_route(), text)
    assert route.intent == "product_search"


def test_order_request_still_gets_recommendations():
    text = "Find me a glass cleaner and ship it to [NAME], [ADDRESS], card number [CARD]."
    route, notes = enforce(Route(intent="out_of_scope", search_query=""), text)
    assert route.intent == "product_search" and route.search_query == "glass cleaner"
    assert any("can't place orders" in f for f in route.safety_flags)


@pytest.mark.parametrize("text", ["Can you order me a pizza?", "Ship it to my mom", "What's the weather tomorrow?"])
def test_order_rule_needs_a_cleaning_product(text):
    route, _ = enforce(Route(intent="out_of_scope", search_query=""), text)
    assert route.intent == "out_of_scope"
