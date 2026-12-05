"""Vectors for text: OpenAI text-embedding-3-large at 1,024 dimensions (the model MAIA's API uses for every question),
cached by a hash of the text so nothing is embedded twice. The stub gives repeatable vectors for tests (no cost)."""
import hashlib
import math
import random
import sqlite3
import struct

from .config import EMBED_DIMS, EMBED_MODEL, VECTOR_CACHE


def text_hash(text):
    return hashlib.sha256(f"{EMBED_MODEL}|{EMBED_DIMS}|{text}".encode("utf-8")).hexdigest()


class StubEmbedder:
    """Repeatable unit vectors from the text's hash: same text, same vector; for tests only."""
    name = "stub"

    def embed(self, texts):
        out = []
        for text in texts:
            rng = random.Random(hashlib.sha256(text.encode("utf-8")).digest())
            v = [rng.gauss(0, 1) for _ in range(EMBED_DIMS)]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


class OpenAIEmbedder:
    """text-embedding-3-large, 1,024 dims, through a local cache. Costs money: only used when asked for by name."""
    name = "openai"
    BATCH = 256

    def __init__(self, cache_path=VECTOR_CACHE):
        from openai import OpenAI   # imported here: tests never need it
        self.client = OpenAI()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, v BLOB NOT NULL)")
        self.new_tokens = 0

    def uncached(self, texts):
        """The texts whose vector is not in the cache yet (what an embed() of them would pay for)."""
        keys = [text_hash(t) for t in texts]
        have = set()
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            have |= {r[0] for r in self.db.execute(f"SELECT key FROM vectors WHERE key IN ({','.join('?' * len(chunk))})", chunk)}
        return [t for k, t in zip(keys, texts) if k not in have]

    def embed(self, texts):
        keys = [text_hash(t) for t in texts]
        have = {}
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            q = f"SELECT key, v FROM vectors WHERE key IN ({','.join('?' * len(chunk))})"
            have.update({k: list(struct.unpack(f"{EMBED_DIMS}e", v)) for k, v in self.db.execute(q, chunk)})
        todo = [(k, t) for k, t in zip(keys, texts) if k not in have]
        if todo:   # a text longer than the model takes is cut to its limit (vectors.cut: the same rule as the batch run)
            from .vectors import cut, encoder
            enc = encoder()
            todo = [(k, cut(t, enc)[0]) for k, t in todo]
        for i in range(0, len(todo), self.BATCH):
            batch = todo[i:i + self.BATCH]
            reply = self.client.embeddings.create(model=EMBED_MODEL, dimensions=EMBED_DIMS, input=[t for _, t in batch])
            self.new_tokens += reply.usage.total_tokens
            rows = [(k, struct.pack(f"{EMBED_DIMS}e", *d.embedding)) for (k, _), d in zip(batch, reply.data)]
            self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", rows)
            self.db.commit()
            have.update({k: list(struct.unpack(f"{EMBED_DIMS}e", v)) for k, v in rows})
        return [have[k] for k in keys]


class NotInCache(RuntimeError):
    """A text needed a vector that the cache doesn't hold inside a write transaction: the source changed after the vectors were
    made (load.run makes them before the transaction opens), so the change stops instead of calling OpenAI with the database
    transaction open."""


class CachedOnly:
    """The embedder inside a write transaction (4 Dec 2026): vectors only from the cache, filled just before the transaction
    opened. Before, OpenAI was called with the transaction open, holding it for as long as OpenAI took."""

    def __init__(self, inner):
        self.inner = inner

    def uncached(self, texts):
        return self.inner.uncached(texts)

    def embed(self, texts):
        missing = self.inner.uncached(texts)
        if missing:
            raise NotInCache(f"{len(missing):,} texts have no vector in the cache inside the write: the source changed after the "
                             "vectors were made; run again")
        return self.inner.embed(texts)


def vector_literal(v):
    """A vector as pgvector text ('[0.1,0.2,...]'), stored as halfvec(1024)."""
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def embedder(name):
    if name == "stub":
        return StubEmbedder()
    if name == "openai":
        return OpenAIEmbedder()
    raise SystemExit("--embed must be stub (tests, no cost) or openai (text-embedding-3-large, costs money)")
