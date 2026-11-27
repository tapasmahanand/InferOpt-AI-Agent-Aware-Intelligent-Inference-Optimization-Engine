"""Conservative response reuse with a shared, bounded embedding service."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import struct
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

CACHE_FORMAT = "response-v2"
MUTABLE = re.compile(
    r"\b(now|today|tomorrow|yesterday|current(?:ly)?|latest|recent|weather|price|balance|stock|news|book|send|pay|delete|my|our|previous|above|this week)\b",
    re.I,
)
SENSITIVE = re.compile(
    r"\b(password|secret|token credential|api[ _-]?key|bearer|ssn|social security)\b|[\w.+-]+@[\w.-]+\.\w+",
    re.I,
)


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def equivalence(text: str) -> str:
    # Only strip an outer politeness marker. Preserve case, punctuation, order,
    # quantities, quoted strings and negations in the complete inner request.
    return re.sub(r"^(?:Please |please )", "", text.strip(), count=1)


def lexical_vector(sentence: str) -> tuple[float, ...]:
    values = [0.0] * 128
    for word in re.findall(r"\w+|[^\w\s]", equivalence(sentence).lower()):
        h = hashlib.blake2s(word.encode(), digest_size=4).digest()
        values[h[0] % len(values)] += 1 if h[1] & 1 else -1
    norm = math.sqrt(sum(x * x for x in values)) or 1
    return tuple(x / norm for x in values)


class Embeddings:
    def __init__(self, path: str = ""):
        self.path = path
        self.model = None
        self.lock = asyncio.Lock()
        self.vectors: OrderedDict[str, tuple] = OrderedDict()
        self.name = "lexical-hash-v1"
        self.failed = False

    async def get(self, sentence: str, namespace: str = "") -> tuple[float, ...]:
        key = digest([namespace, self.path, sentence])
        if not self.path or self.failed:
            if key in self.vectors:
                self.vectors.move_to_end(key)
                return self.vectors[key]
            vector = lexical_vector(sentence)
            self.vectors[key] = vector
            if len(self.vectors) > 2048:
                self.vectors.popitem(last=False)
            return vector
        async with self.lock:
            if key in self.vectors:
                self.vectors.move_to_end(key)
                return self.vectors[key]
            try:
                if self.model is None:
                    from sentence_transformers import SentenceTransformer

                    self.model = await asyncio.to_thread(
                        SentenceTransformer, self.path, local_files_only=True
                    )
                    self.name = "local-bge:" + digest(self.path)[:12]
                vec = tuple(
                    float(x)
                    for x in await asyncio.to_thread(
                        self.model.encode, sentence, normalize_embeddings=True, show_progress_bar=False
                    )
                )
                self.vectors[key] = vec
                if len(self.vectors) > 2048:
                    self.vectors.popitem(last=False)
                return vec
            except (ImportError, RuntimeError, ValueError, OSError):
                self.failed = True
                self.name = "lexical-hash-v1"
                return lexical_vector(sentence)


@dataclass(frozen=True)
class CacheKey:
    partition: str
    exact: str
    text: str


class Cache:
    def __init__(
        self, redis_url: str = "", embedding_path: str = "", version: str = "1", limit: int = 512
    ):
        self.redis = (
            Redis.from_url(redis_url, socket_connect_timeout=0.3, socket_timeout=0.5)
            if redis_url
            else None
        )
        self.embeddings = Embeddings(embedding_path)
        self.version = version
        self.limit = limit
        self.local: OrderedDict[str, tuple] = OrderedDict()
        self.locks: dict[str, tuple[asyncio.Lock, int]] = {}
        self.offline_until = 0.0
        self.indices: set[str] = set()

    def key(self, tenant: str, epoch: int, mode: str, req: dict) -> CacheKey | None:
        meta = req.get("metadata", {})
        messages = req["messages"]
        if (
            meta.get("cache") is False
            or len(messages) != 1
            or messages[0]["role"] != "user"
            or req.get("tools")
            or req.get("temperature", 0) != 0
            or req.get("top_p", 1) != 1
        ):
            return None
        text = messages[0]["content"]
        if (
            not isinstance(text, str)
            or len(text) > 8192
            or MUTABLE.search(text)
            or SENSITIVE.search(text)
        ):
            return None
        # Exact and semantic reuse are opt-in for caller-attested immutable context.
        if not meta.get("cache_safe", False):
            return None
        generation = {
            k: v
            for k, v in req.items()
            if k not in {"messages", "metadata", "stream", "stream_options", "user"}
            and not k.startswith("_")
        }
        context = {
            k: v
            for k, v in meta.items()
            if k
            not in {
                "workflow_id",
                "agent_id",
                "cache",
                "cache_safe",
                "budget",
                "agent_budget",
                "priority",
            }
        }
        partition = digest([CACHE_FORMAT, self.version, epoch, tenant, mode, generation, context])
        return CacheKey(partition, digest([partition, text]), text)

    @asynccontextmanager
    async def coalesce(self, key: CacheKey | None):
        if key is None:
            yield
            return
        lock, users = self.locks.get(key.exact, (asyncio.Lock(), 0))
        self.locks[key.exact] = lock, users + 1
        try:
            async with lock:
                yield
        finally:
            _, users = self.locks[key.exact]
            if users == 1:
                del self.locks[key.exact]
            else:
                self.locks[key.exact] = lock, users - 1

    @property
    def connected(self):
        return self.redis and time.monotonic() >= self.offline_until

    async def _index(self, dim: int) -> str:
        name = f"inferopt_vec_{dim}_v2"
        if name not in self.indices:
            try:
                await self.redis.execute_command(
                    "FT.CREATE",
                    name,
                    "ON",
                    "HASH",
                    "PREFIX",
                    "1",
                    f"io:vec:{dim}:",
                    "SCHEMA",
                    "part",
                    "TAG",
                    "embedding",
                    "VECTOR",
                    "FLAT",
                    "6",
                    "TYPE",
                    "FLOAT32",
                    "DIM",
                    dim,
                    "DISTANCE_METRIC",
                    "COSINE",
                )
            except RedisError as exc:
                if "already exists" not in str(exc).lower():
                    raise
            self.indices.add(name)
        return name

    @staticmethod
    def _valid(record: dict, key: CacheKey) -> bool:
        return (
            record["part"] == key.partition
            and record["proof"] == digest(equivalence(key.text))
            and record["expires"] > time.time()
        )

    async def find(self, key: CacheKey) -> tuple[str, dict | None]:
        current = time.time()
        row = self.local.get(key.exact)
        if row and self._valid(row[0], key):
            self.local.move_to_end(key.exact)
            return "exact", row[0]["answer"]
        if self.connected:
            try:
                raw = await self.redis.get("io:exact:" + key.exact)
                if raw:
                    record = json.loads(raw)
                    if self._valid(record, key):
                        return "exact", record["answer"]
            except (RedisError, ValueError, KeyError):
                self.offline_until = time.monotonic() + 10
        vector = await self.embeddings.get(key.text, key.partition)
        if self.connected:
            try:
                name = await self._index(len(vector))
                query = f"(@part:{{{key.partition}}})=>[KNN 1 @embedding $v AS distance]"
                result = await self.redis.execute_command(
                    "FT.SEARCH",
                    name,
                    query,
                    "PARAMS",
                    2,
                    "v",
                    struct.pack(f"<{len(vector)}f", *vector),
                    "SORTBY",
                    "distance",
                    "RETURN",
                    2,
                    "distance",
                    "record",
                    "DIALECT",
                    2,
                )
                if len(result) >= 3:
                    fields = dict(zip(result[2][::2], result[2][1::2], strict=True))
                    record = json.loads(fields[b"record"])
                    if float(fields[b"distance"]) <= 0.08 and self._valid(record, key):
                        return "semantic", record["answer"]
            except (RedisError, ValueError, KeyError):
                self.offline_until = time.monotonic() + 10
        for record, stored in reversed(self.local.values()):
            if (
                record["expires"] <= current
                or not self._valid(record, key)
                or len(stored) != len(vector)
            ):
                continue
            if sum(x * y for x, y in zip(vector, stored, strict=True)) >= 0.92:
                return "semantic", record["answer"]
        return "miss", None

    async def put(self, key: CacheKey, answer: dict, elapsed_ms: float) -> bool:
        if len(json.dumps(answer)) > 32000 or answer["choices"][0]["finish_reason"] != "stop":
            return False
        vector = await self.embeddings.get(key.text, key.partition)
        ttl = int(min(3600, max(60, 120 + elapsed_ms * 0.5)))
        record = {
            "part": key.partition,
            "proof": digest(equivalence(key.text)),
            "expires": time.time() + ttl,
            "answer": answer,
            "avoided_ms_estimate": elapsed_ms,
        }
        self.local[key.exact] = (record, vector)
        self.local.move_to_end(key.exact)
        if len(self.local) > self.limit:
            self.local.popitem(last=False)
        if self.connected:
            blob = json.dumps(record)
            try:
                await self.redis.set("io:exact:" + key.exact, blob, ex=ttl)
                await self._index(len(vector))
                row = f"io:vec:{len(vector)}:{key.exact}"
                async with self.redis.pipeline(transaction=True) as pipe:
                    pipe.hset(
                        row,
                        mapping={
                            "part": key.partition,
                            "record": blob,
                            "embedding": struct.pack(f"<{len(vector)}f", *vector),
                        },
                    )
                    pipe.expire(row, ttl)
                    await pipe.execute()
            except RedisError:
                self.offline_until = time.monotonic() + 10
        return True

    async def close(self):
        if self.redis:
            await self.redis.aclose()
