import asyncio
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(BASE_DIR),
)

from app.cache.redis_client import RedisClient


async def main():

    redis_client = RedisClient()

    print("=" * 60)
    print("REDIS ASYNC TEST")
    print("=" * 60)

    # --------------------------------------------------
    # PING
    # --------------------------------------------------

    print("\n1. Testing connection...")

    connected = await redis_client.ping()

    print(
        f"Redis connected: {connected}"
    )

    # --------------------------------------------------
    # SET
    # --------------------------------------------------

    print("\n2. Testing SET...")

    await redis_client.set(
        key="test:recipe",
        value="Chicken Tomato Rice",
        ttl=60,
    )

    print("SET successful")

    # --------------------------------------------------
    # GET
    # --------------------------------------------------

    print("\n3. Testing GET...")

    value = await redis_client.get(
        "test:recipe"
    )

    print(
        f"Retrieved: {value}"
    )

    # --------------------------------------------------
    # DELETE
    # --------------------------------------------------

    print("\n4. Testing DELETE...")

    await redis_client.delete(
        "test:recipe"
    )

    value = await redis_client.get(
        "test:recipe"
    )

    print(
        f"After delete: {value}"
    )

    # --------------------------------------------------
    # CLOSE
    # --------------------------------------------------

    await redis_client.close()

    print("\nRedis async test completed.")


if __name__ == "__main__":
    asyncio.run(main())