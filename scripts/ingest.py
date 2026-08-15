import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from app.retrieval.vector_store import RecipeVectorStore


DATA_FILE = BASE_DIR / "data" / "recipes.json"
CHROMA_DIR = BASE_DIR / "chroma_db"


def load_recipes():
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    recipes = load_recipes()

    print(f"Loaded {len(recipes)} recipes")

    vector_store = RecipeVectorStore(
        persist_directory=str(CHROMA_DIR)
    )

    vector_store.add_recipes(recipes)

    print("Recipes successfully embedded and stored in ChromaDB")


if __name__ == "__main__":
    main()