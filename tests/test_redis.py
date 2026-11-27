import asyncio
import os

import pytest

from inferopt.engine import Engine


@pytest.mark.skipif(not os.getenv("INFEROPT_TEST_REDIS"), reason="Redis vector service is optional")
def test_redis_exact_and_semantic_across_instances(tmp_path):
    async def run():
        path = tmp_path / "redis.sqlite"
        a = Engine(db_path=path, redis_url=os.environ["INFEROPT_TEST_REDIS"])
        b = Engine(db_path=path, redis_url=os.environ["INFEROPT_TEST_REDIS"])

        def req(text):
            return {"messages": [{"role": "user", "content": text}], "metadata": {"cache_safe": True}}

        try:
            assert (await a.complete(req("Compute 35 + 16"), "redis-integration"))["x_inferopt"][
                "cache"
            ] == "miss"
            assert (await b.complete(req("Compute 35 + 16"), "redis-integration"))["x_inferopt"][
                "cache"
            ] == "exact"
            hit = await b.complete(req("Please Compute 35 + 16"), "redis-integration")
            assert hit["x_inferopt"]["cache"] == "semantic"
            assert hit["choices"][0]["message"]["content"] == "51"
            assert not b.cache.local
        finally:
            await a.close()
            await b.close()

    asyncio.run(run())
