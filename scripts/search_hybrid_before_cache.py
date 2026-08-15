import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))


# ============================================================
# IMPORTS
# ============================================================

from app.retrieval.vector_store import RecipeVectorStore
from app.retrieval.bm25 import RecipeBM25
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingredient_matcher import IngredientMatcher
from app.retrieval.cross_encoder import RecipeReranker


# ============================================================
# PATHS
# ============================================================

CHROMA_DIR = BASE_DIR / "chroma_db"

RECIPES_FILE = BASE_DIR / "data" / "recipes.json"


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Initialize vector store
    # --------------------------------------------------------

    print("\nLoading vector store...")

    vector_store = RecipeVectorStore(
        persist_directory=str(CHROMA_DIR)
    )

    # --------------------------------------------------------
    # 2. Initialize BM25
    # --------------------------------------------------------

    print("Loading BM25...")

    bm25 = RecipeBM25(
        recipes_file=str(RECIPES_FILE)
    )

    # --------------------------------------------------------
    # 3. Initialize ingredient matcher
    # --------------------------------------------------------

    print("Loading ingredient matcher...")

    ingredient_matcher = IngredientMatcher()

    # --------------------------------------------------------
    # 4. Initialize hybrid retriever
    # --------------------------------------------------------

    hybrid = HybridRetriever(
        vector_store=vector_store,
        bm25=bm25,
        ingredient_matcher=ingredient_matcher,
    )

    # --------------------------------------------------------
    # 5. Initialize cross-encoder reranker
    # --------------------------------------------------------

    print("Loading cross-encoder reranker...")

    reranker = RecipeReranker()

    # --------------------------------------------------------
    # 6. User query
    # --------------------------------------------------------

    query = "chicken tomato rice"

    # --------------------------------------------------------
    # 7. Ingredients available in the kitchen
    # --------------------------------------------------------

    available_ingredients = [
        "chicken",
        "tomatoes",
        "rice",
    ]

    # ========================================================
    # DISPLAY QUERY
    # ========================================================

    print("\n" + "=" * 60)
    print("QUERY")
    print("=" * 60)

    print(query)

    print("\n" + "=" * 60)
    print("AVAILABLE INGREDIENTS")
    print("=" * 60)

    print(
        ", ".join(
            available_ingredients
        )
    )

    # ========================================================
    # HYBRID RETRIEVAL
    # ========================================================

    print("\n" + "=" * 60)
    print("RUNNING HYBRID RETRIEVAL")
    print("=" * 60)

    results = hybrid.search(
        query=query,
        available_ingredients=available_ingredients,

        # Retrieve more candidates before reranking.
        candidate_k=10,

        # We will take the final top 5 after reranking.
        top_k=10,
    )

    print(
        f"\nRetrieved {len(results)} candidates."
    )

    # ========================================================
    # CROSS-ENCODER RERANKING
    # ========================================================

    print("\n" + "=" * 60)
    print("CROSS-ENCODER RERANKING")
    print("=" * 60)

    results = reranker.rerank(
        query=query,
        candidates=results,
        top_k=5,
    )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 60)
    print("FINAL RERANKED RESULTS")
    print("=" * 60)

    for rank, result in enumerate(
        results,
        start=1,
    ):

        recipe = result["recipe"]

        print(f"\n#{rank}")

        print(
            f"Recipe ID : "
            f"{result['recipe_id']}"
        )

        print(
            f"Name      : "
            f"{recipe['name']}"
        )

        print(
            f"RRF Score : "
            f"{result['rrf_score']:.6f}"
        )

        print(
            f"Reranker  : "
            f"{result['reranker_score']:.4f}"
        )

        print(
            f"Coverage  : "
            f"{result['ingredient_coverage'] * 100:.1f}%"
        )

        print(
            "Matched   : "
            + ", ".join(
                result["matched_ingredients"]
            )
        )

        print(
            "Missing   : "
            + ", ".join(
                result["missing_ingredients"]
            )
        )

        print(
            "Ingredients: "
            + ", ".join(
                recipe["ingredients"]
            )
        )

        print(
            "Description: "
            + recipe.get(
                "description",
                "",
            )
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()