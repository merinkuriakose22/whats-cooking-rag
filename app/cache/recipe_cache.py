import json

from app.cache.redis_client import RedisClient


class RecipeCache:

    def __init__(
        self,
        redis_client: RedisClient | None = None,
    ):
        self.redis = redis_client or RedisClient()

    def make_key(
        self,
        ingredients: list[str],
    ) -> str:
        normalized = sorted(
            ingredient.strip().lower()
            for ingredient in ingredients
            if ingredient.strip()
        )

        ingredient_string = ",".join(normalized)

        return f"recipes:search:{ingredient_string}"

    async def get(
        self,
        ingredients: list[str],
    ):
        key = self.make_key(ingredients)

        cached = await self.redis.get(key)

        if cached is None:
            return None

        return json.loads(cached)

    async def set(
        self,
        ingredients: list[str],
        results,
        ttl: int = 300,
    ):
        key = self.make_key(ingredients)

        await self.redis.set(
            key,
            json.dumps(results),
            ttl=ttl,
        )

    async def delete(
        self,
        ingredients: list[str],
    ):
        key = self.make_key(ingredients)

        await self.redis.delete(key)