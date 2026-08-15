import asyncio
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(BASE_DIR),
)

from app.cache.recipe_cache import RecipeCache


async def main():

    cache = RecipeCache()

    ingredients = [
        "chicken",
        "tomatoes",
        "rice",
    ]

    fake_results = [
        {
            "recipe_id": "recipe_001",
            "name": "Chicken Tomato Rice",
            "coverage": 37.5,
        },
        {
            "recipe_id": "recipe_003",
            "name": "Chicken Fried Rice",
            "coverage": 25.0,
        },
    ]

    print("=" * 60)
    print("RECIPE CACHE TEST")
    print("=" * 60)

    # --------------------------------------------------
    # CACHE MISS
    # --------------------------------------------------

    print("\n1. Testing cache MISS...")

    await cache.delete(ingredients)

    result = await cache.get(ingredients)

    print(f"Result: {result}")

    # --------------------------------------------------
    # CACHE SET
    # --------------------------------------------------

    print("\n2. Storing results...")

    await cache.set(
        ingredients,
        fake_results,
        ttl=300,
    )

    print("Results stored.")

    # --------------------------------------------------
    # CACHE HIT
    # --------------------------------------------------

    print("\n3. Testing cache HIT...")

    result = await cache.get(ingredients)

    print("Cached result:")

    for recipe in result:
        print(
            f"  {recipe['recipe_id']} - "
            f"{recipe['name']}"
        )

    # --------------------------------------------------
    # KEY NORMALIZATION
    # --------------------------------------------------

    print("\n4. Testing normalization...")

    reordered = [
        "rice",
        "tomatoes",
        "chicken",
    ]

    result = await cache.get(reordered)

    print(
        "Reordered ingredients returned:",
        result is not None,
    )

    # --------------------------------------------------
    # DELETE
    # --------------------------------------------------

    print("\n5. Testing DELETE...")

    await cache.delete(ingredients)

    result = await cache.get(ingredients)

    print(
        f"After delete: {result}"
    )
    await cache.redis.close()

    print("\nRecipe cache test completed.")


if __name__ == "__main__":
    asyncio.run(main())