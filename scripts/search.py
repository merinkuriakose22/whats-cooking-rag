import sys
from pathlib import Path

# Project root: C:\whats cooking
BASE_DIR = Path(__file__).resolve().parent.parent

# Make the project root available to Python
sys.path.insert(0, str(BASE_DIR))

from app.retrieval.vector_store import RecipeVectorStore


CHROMA_DIR = BASE_DIR / "chroma_db"


def main():
    vector_store = RecipeVectorStore(
        persist_directory=str(CHROMA_DIR)
    )

    query = "I have chicken, tomatoes and rice"

    results = vector_store.search(
        query=query,
        top_k=5,
    )

    print("\n" + "=" * 60)
    print("QUERY")
    print("=" * 60)
    print(query)

    print("\n" + "=" * 60)
    print("SEMANTIC SEARCH RESULTS")
    print("=" * 60)

    ids = results["ids"][0]
    documents = results["documents"][0]
    distances = results["distances"][0]

    for rank, (recipe_id, document, distance) in enumerate(
        zip(ids, documents, distances),
        start=1,
    ):
        print(f"\n#{rank}")
        print(f"Recipe ID : {recipe_id}")
        print(f"Distance  : {distance:.4f}")
        print(document)


if __name__ == "__main__":
    main()