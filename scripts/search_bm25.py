import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from app.retrieval.bm25 import RecipeBM25


RECIPES_FILE = BASE_DIR / "data" / "recipes.json"


def main():

    bm25 = RecipeBM25(
        recipes_file=str(RECIPES_FILE)
    )

    query = "chicken tomato rice"

    results = bm25.search(
        query=query,
        top_k=5,
    )

    print("\n" + "=" * 60)
    print("QUERY")
    print("=" * 60)

    print(query)

    print("\n" + "=" * 60)
    print("BM25 RESULTS")
    print("=" * 60)

    for rank, result in enumerate(
        results,
        start=1,
    ):

        recipe = result["recipe"]

        print(f"\n#{rank}")

        print(f"Recipe ID : {recipe['id']}")
        print(f"Name      : {recipe['name']}")
        print(f"BM25 Score: {result['score']:.4f}")

        print(
            "Ingredients: "
            + ", ".join(recipe["ingredients"])
        )


if __name__ == "__main__":
    main()