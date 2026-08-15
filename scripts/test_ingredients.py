import sys
from pathlib import Path

# Project root: C:\whats cooking
BASE_DIR = Path(__file__).resolve().parent.parent

# Allow Python to find the app package
sys.path.insert(0, str(BASE_DIR))

from app.retrieval.ingredient_matcher import IngredientMatcher


def main():

    matcher = IngredientMatcher()

    available = [
        "chicken",
        "tomatoes",
        "rice",
    ]

    recipe = [
        "chicken",
        "tomato",
        "rice",
        "onion",
        "garlic",
        "olive oil",
        "salt",
        "pepper",
    ]

    result = matcher.match(
        available,
        recipe,
    )

    print("\nAvailable:")
    print(available)

    print("\nRecipe:")
    print(recipe)

    print("\nMatched:")
    print(result["matched"])

    print("\nMissing:")
    print(result["missing"])

    print("\nCoverage:")
    print(
        f"{result['coverage'] * 100:.1f}%"
    )


if __name__ == "__main__":
    main()