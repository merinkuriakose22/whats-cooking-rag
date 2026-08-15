import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from sentence_transformers import CrossEncoder


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(BASE_DIR),
)


# ============================================================
# APPLICATION IMPORTS
# ============================================================

from app.cache.recipe_cache import RecipeCache
from app.retrieval.vector_store import RecipeVectorStore
from app.retrieval.bm25 import RecipeBM25
from app.retrieval.ingredient_matcher import IngredientMatcher


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = BASE_DIR / "data" / "recipes.json"

QUERY = "chicken tomato rice"

AVAILABLE_INGREDIENTS = [
    "chicken",
    "tomatoes",
    "rice",
]

TOP_K = 5

RRF_K = 60

CACHE_TTL = 300

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ============================================================
# DISPLAY
# ============================================================

def print_results(
    results: list[dict[str, Any]],
    from_cache: bool = False,
) -> None:

    print("\n" + "=" * 60)

    if from_cache:
        print("FINAL RESULTS FROM REDIS CACHE")
    else:
        print("FINAL RERANKED RESULTS")

    print("=" * 60)

    for index, result in enumerate(
        results,
        start=1,
    ):

        print(f"\n#{index}")

        print(
            f"Recipe ID : {result['recipe_id']}"
        )

        print(
            f"Name      : {result['name']}"
        )

        print(
            f"RRF Score : "
            f"{result.get('rrf_score', 0.0):.6f}"
        )

        print(
            f"Reranker  : "
            f"{result.get('reranker_score', 0.0):.4f}"
        )

        print(
            f"Coverage  : "
            f"{result.get('coverage', 0.0):.1f}%"
        )

        print(
            f"Matched   : "
            f"{', '.join(result.get('matched', []))}"
        )

        print(
            f"Missing   : "
            f"{', '.join(result.get('missing', []))}"
        )

        print(
            f"Ingredients: "
            f"{', '.join(result['ingredients'])}"
        )

        print(
            f"Description: "
            f"{result['description']}"
        )


# ============================================================
# VECTOR RESULT CONVERSION
# ============================================================

def parse_vector_results(
    vector_results: dict[str, Any],
) -> list[dict[str, Any]]:

    results = []

    ids = vector_results.get("ids", [[]])[0]

    documents = vector_results.get(
        "documents",
        [[]],
    )[0]

    metadatas = vector_results.get(
        "metadatas",
        [[]],
    )[0]

    distances = vector_results.get(
        "distances",
        [[]],
    )[0]

    for index, recipe_id in enumerate(ids):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        )

        document = (
            documents[index]
            if index < len(documents)
            else ""
        )

        distance = (
            distances[index]
            if index < len(distances)
            else 0.0
        )

        ingredients_string = metadata.get(
            "ingredients",
            "",
        )

        ingredients = [
            item.strip()
            for item in ingredients_string.split(",")
            if item.strip()
        ]

        name = metadata.get(
            "name",
            recipe_id,
        )

        results.append(
            {
                "recipe_id": recipe_id,
                "name": name,
                "ingredients": ingredients,
                "description": document,
                "distance": float(distance),
            }
        )

    return results


# ============================================================
# MAIN
# ============================================================

async def main():

    # ========================================================
    # LOAD REDIS
    # ========================================================

    print("\nLoading Redis cache...")

    cache = RecipeCache()

    # ========================================================
    # AVAILABLE INGREDIENTS
    # ========================================================

    ingredients = AVAILABLE_INGREDIENTS

    print("\n" + "=" * 60)
    print("QUERY")
    print("=" * 60)

    print(QUERY)

    print("\n" + "=" * 60)
    print("AVAILABLE INGREDIENTS")
    print("=" * 60)

    print(
        ", ".join(ingredients)
    )

    # ========================================================
    # REDIS CACHE CHECK
    # ========================================================

    print("\n" + "=" * 60)
    print("CHECKING REDIS CACHE")
    print("=" * 60)

    cached_results = await cache.get(
        ingredients
    )

    if cached_results is not None:

        print("\nCACHE HIT")

        print_results(
            cached_results,
            from_cache=True,
        )

        await cache.redis.close()

        return

    print("\nCACHE MISS")

    # ========================================================
    # LOAD VECTOR STORE
    # ========================================================

    print("\nLoading vector store...")

    vector_store = RecipeVectorStore()

    # ========================================================
    # LOAD BM25
    # ========================================================

    print("Loading BM25...")

    bm25 = RecipeBM25(
        str(DATA_FILE)
    )

    # ========================================================
    # LOAD INGREDIENT MATCHER
    # ========================================================

    print("Loading ingredient matcher...")

    matcher = IngredientMatcher()

    # ========================================================
    # LOAD CROSS ENCODER
    # ========================================================

    print("Loading cross-encoder reranker...")

    reranker = CrossEncoder(
        RERANKER_MODEL
    )

    # ========================================================
    # VECTOR SEARCH
    # ========================================================

    print("\n" + "=" * 60)
    print("RUNNING HYBRID RETRIEVAL")
    print("=" * 60)

    vector_raw = vector_store.search(
        QUERY,
        top_k=TOP_K,
    )

    vector_results = parse_vector_results(
        vector_raw
    )

    # ========================================================
    # BM25 SEARCH
    # ========================================================

    bm25_results = bm25.search(
        QUERY,
        top_k=TOP_K,
    )

    # ========================================================
    # RRF
    # ========================================================

    rrf = {}

    # --------------------------------------------------------
    # Dense ranking
    # --------------------------------------------------------

    for rank, result in enumerate(
        vector_results,
        start=1,
    ):

        recipe_id = result["recipe_id"]

        if recipe_id not in rrf:

            rrf[recipe_id] = {
                "recipe": result,
                "rrf_score": 0.0,
            }

        rrf[recipe_id]["rrf_score"] += (
            1 / (RRF_K + rank)
        )

    # --------------------------------------------------------
    # BM25 ranking
    # --------------------------------------------------------

    for rank, result in enumerate(
        bm25_results,
        start=1,
    ):

        recipe = result["recipe"]

        recipe_id = recipe["id"]

        if recipe_id not in rrf:

            rrf[recipe_id] = {
                "recipe": recipe,
                "rrf_score": 0.0,
            }

        rrf[recipe_id]["recipe"] = recipe

        rrf[recipe_id]["rrf_score"] += (
            1 / (RRF_K + rank)
        )

    # ========================================================
    # BUILD CANDIDATES
    # ========================================================

    candidates = []

    for recipe_id, item in rrf.items():

        recipe = item["recipe"]

        candidates.append(
            {
                "recipe_id": recipe_id,
                "name": recipe["name"],
                "ingredients": recipe["ingredients"],
                "description": recipe["description"],
                "rrf_score": float(
                    item["rrf_score"]
                ),
            }
        )

    candidates.sort(
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    print(
        f"\nRetrieved {len(candidates)} candidates."
    )

    # ========================================================
    # INGREDIENT MATCHING
    # ========================================================

    for candidate in candidates:

        match = matcher.match(
            ingredients,
            candidate["ingredients"],
        )

        candidate["matched"] = match[
            "matched"
        ]

        candidate["missing"] = match[
            "missing"
        ]

        # IngredientMatcher returns 0.0 -> 1.0
        # Display/cache as percentage.
        candidate["coverage"] = (
            match["coverage"] * 100
        )

    # ========================================================
    # CROSS ENCODER RERANKING
    # ========================================================

    print("\n" + "=" * 60)
    print("CROSS-ENCODER RERANKING")
    print("=" * 60)

    pairs = []

    for candidate in candidates:

        recipe_text = (
            f"Recipe: {candidate['name']}. "
            f"Ingredients: "
            f"{', '.join(candidate['ingredients'])}. "
            f"Description: "
            f"{candidate['description']}"
        )

        pairs.append(
            (
                QUERY,
                recipe_text,
            )
        )

    reranker_scores = reranker.predict(
        pairs
    )

    for candidate, score in zip(
        candidates,
        reranker_scores,
    ):

        candidate["reranker_score"] = float(
            score
        )

    # ========================================================
    # FINAL SORT
    # ========================================================

    candidates.sort(
        key=lambda item: item["reranker_score"],
        reverse=True,
    )

    final_results = candidates[:TOP_K]

    # ========================================================
    # DISPLAY
    # ========================================================

    print_results(
        final_results
    )

    # ========================================================
    # REDIS SET
    # ========================================================

    print("\n" + "=" * 60)
    print("STORING RESULTS IN REDIS")
    print("=" * 60)

    await cache.set(
        ingredients,
        final_results,
        ttl=CACHE_TTL,
    )

    print(
        f"Results cached for {CACHE_TTL} seconds."
    )

    # ========================================================
    # CLOSE REDIS
    # ========================================================

    await cache.redis.close()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    asyncio.run(main())