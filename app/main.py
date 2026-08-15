from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.services.recipe_assistant import RecipeAssistant


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="What's Cooking API",
    description="Recipe recommendation API using hybrid retrieval",
    version="1.0.0",
)


# ============================================================
# SERVICE
# ============================================================

print("Initializing recipe assistant...")

assistant = RecipeAssistant()

print("Recipe assistant initialized.")


# ============================================================
# REQUEST MODELS
# ============================================================

class SearchRequest(BaseModel):
    ingredients: list[str] = Field(
        ...,
        min_length=1,
        description="Ingredients currently available to the user.",
        examples=[["chicken", "tomatoes", "rice"]],
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of recipes to return.",
    )


# ============================================================
# RESPONSE MODELS
# ============================================================

class RecipeResult(BaseModel):
    id: str
    name: str
    ingredients: list[str]
    pantry_ingredients: list[str] = []
    description: str

    rrf_score: float
    ingredient_score: float
    final_score: float

    matched: list[str]
    missing: list[str]
    missing_pantry: list[str]

    coverage: float
    required_coverage: float

    match_type: str
    confidence: str


class SearchResponse(BaseModel):
    ingredients: list[str]
    recommendation: str | None
    reason: str

    shopping_list: list[str]
    pantry_items: list[str]

    results: list[RecipeResult]


class HealthResponse(BaseModel):
    status: str


class RootResponse(BaseModel):
    message: str


# ============================================================
# ROOT
# ============================================================

@app.get(
    "/",
    response_model=RootResponse,
)
async def root() -> RootResponse:
    return RootResponse(
        message="What's Cooking API is running"
    )


# ============================================================
# HEALTH
# ============================================================

@app.get(
    "/health",
    response_model=HealthResponse,
)
async def health() -> HealthResponse:
    return HealthResponse(
        status="healthy"
    )


# ============================================================
# SEARCH
# ============================================================

@app.post(
    "/search",
    response_model=SearchResponse,
)
async def search(
    request: SearchRequest,
) -> SearchResponse:

    try:
        result: dict[str, Any] = assistant.recommend(
            ingredients=request.ingredients,
            top_k=request.top_k,
        )

        return SearchResponse(
            **result
        )

    except Exception as exc:
        print(
            f"Search error: {type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Recipe search failed.",
        ) from exc