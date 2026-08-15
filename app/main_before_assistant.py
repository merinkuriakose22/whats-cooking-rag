from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.services.recipe_search import RecipeSearchService


app = FastAPI(
    title="What's Cooking API",
    description="Recipe recommendation API using hybrid retrieval",
    version="1.0.0",
)


# --------------------------------------------------
# Services
# --------------------------------------------------

print("Initializing recipe search service...")

recipe_search = RecipeSearchService()

print("Recipe search service initialized.")


# --------------------------------------------------
# Request / Response Models
# --------------------------------------------------

class SearchRequest(BaseModel):
    ingredients: list[str] = Field(
        ...,
        min_length=1,
        description="Ingredients currently available in the kitchen",
    )


class RecipeResult(BaseModel):
    id: str
    name: str
    ingredients: list[str]
    description: str

    rrf_score: float

    matched: list[str]
    missing: list[str]

    coverage: float


class SearchResponse(BaseModel):
    ingredients: list[str]
    results: list[RecipeResult]


# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.get("/")
async def root():
    return {
        "message": "What's Cooking API is running"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy"
    }


@app.post(
    "/search",
    response_model=SearchResponse,
)
async def search(request: SearchRequest):

    results = recipe_search.search(
        request.ingredients
    )

    return {
        "ingredients": request.ingredients,
        "results": results,
    }