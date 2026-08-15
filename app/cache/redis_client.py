import redis.asyncio as redis


class RedisClient:

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
    ):
        self.client = redis.Redis(
            host=host,
            port=port,
            db=db,
            decode_responses=True,
        )

    async def ping(self) -> bool:
        return await self.client.ping()

    async def set(
        self,
        key: str,
        value: str,
        ttl: int = 300,
    ) -> None:
        await self.client.set(
            key,
            value,
            ex=ttl,
        )

    async def get(
        self,
        key: str,
    ):
        return await self.client.get(key)

    async def delete(
        self,
        key: str,
    ) -> None:
        await self.client.delete(key)

    async def close(self) -> None:
        await self.client.aclose()