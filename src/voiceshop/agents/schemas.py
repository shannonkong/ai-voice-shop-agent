"""Typed outputs the LLM nodes must produce. Kept flat and simple (Optional fields,
string enums, lists) so every provider's structured-output mode can handle them."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..data.ingest import CLEANING_ATTRIBUTES, CLEANING_HAZARDS

Attribute = Literal[tuple(CLEANING_ATTRIBUTES)]   # type: ignore[valid-type]
Hazard = Literal[tuple(CLEANING_HAZARDS)]         # type: ignore[valid-type]
Intent = Literal["product_search", "product_comparison", "price_check", "product_question",
                 "safety_question", "clarify", "out_of_scope", "unsafe"]
Sort = Literal["relevance", "rating", "price", "price_per_oz"]


class Constraints(BaseModel):
    product_type: str | None = Field(None, description="Kind of product, e.g. 'stainless steel cleaner', 'glass cleaner'.")
    surfaces: list[str] = Field(default_factory=list, description="Surfaces or materials to clean, e.g. 'hardwood', 'granite'.")
    max_price: float | None = Field(None, description="Budget ceiling in USD, only if the user gave one.")
    min_price: float | None = None
    brands: list[str] = Field(default_factory=list, description="Brands the user asked for.")
    must_have: list[Attribute] = Field(default_factory=list, description="Tags the user REQUIRES (all must match).")
    any_of: list[Attribute] = Field(default_factory=list, description="Broad preference satisfied by any one tag, e.g. eco-friendly -> eco_friendly, plant_based, biodegradable.")
    avoid_hazards: list[Hazard] = Field(default_factory=list, description="Hazards the user wants to avoid, e.g. 'no bleach' -> contains_bleach.")
    scent: str | None = Field(None, description="'scented' for any scent, or a specific scent word (lemon, lavender). Unscented -> must_have fragrance_free.")
    min_rating: float | None = None
    sort: Sort = Field("relevance", description="'price' for cheapest/most affordable, 'rating' for best/highest rated, 'price_per_oz' for best value.")


class Route(BaseModel):
    intent: Intent
    search_query: str = Field(description="Short retrieval query rewritten from the request (product type + key qualities), without price words.")
    constraints: Constraints = Field(default_factory=Constraints)
    needs_live_data: bool = Field(False, description="True if the user asks for current/latest price, availability, in stock, or 'right now'.")
    safety_flags: list[str] = Field(default_factory=list, description="Short notes on safety concerns in the request.")
    clarifying_question: str | None = Field(None, description="Only for intent='clarify': one short question.")
    reasoning: str = Field("", description="One sentence explaining the routing decision.")


class Pick(BaseModel):
    doc_id: str = Field(description="doc_id of a product from the evidence. Never invent one.")
    reason: str = Field(description="Why it fits, max 25 words, only facts present in the evidence.")
    review_ids: list[str] = Field(default_factory=list, description="review_id values from THIS product's evidence that support the reason.")


class AnswerDraft(BaseModel):
    picks: list[Pick] = Field(default_factory=list, description="1-3 products, best first. Empty for safety answers or when nothing fits.")
    spoken_summary: str = Field(description="What the assistant says aloud: max 40 words (about 15 seconds), no URLs, no doc_ids, no markdown.")
    answer_text: str = Field(description="On-screen answer, 2-4 sentences. Cite products as [doc_id] and reviews as [review_id].")
    follow_up_question: str | None = Field(None, description="Optional short question to continue, e.g. cheapest vs highest rated.")
    caveats: list[str] = Field(default_factory=list, description="Short notes: unknown prices, budget not met, price conflicts, safety.")
