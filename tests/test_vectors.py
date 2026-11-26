"""The vector run (maia_ingest/vectors.py) end to end on a fresh local database, with a fake OpenAI that answers as the Batch API
does (no calls, no cost): every missing vector is filled, nothing is paid twice, failed and expired batches are retried, the
comments' index is dropped and rebuilt, and too-long texts are cut.
  ../.venv/bin/python -m pytest tests/test_vectors.py -q
"""
import base64
import io
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psycopg
import pytest

from maia_ingest import load, vectors as V
from maia_ingest.embed import StubEmbedder

HERE = Path(__file__).resolve().parent.parent
MIGRATE = HERE.parent / "maia-db" / "migrate.py"
ADMIN = os.getenv("MAIA_TEST_ADMIN_URL", "postgresql://postgres:maia-local@localhost:5433/postgres")
BUGALHO = 257081   # small: ~1,200 comments, cards, X posts
STUB = StubEmbedder()


class FakeOpenAI:
    """files.create / files.content / batches.create / batches.retrieve, as the Batch API answers. The first batch expires, and one
    request in the second fails, so the retries are tested too."""

    def __init__(self):
        self.files, self.batches, self.sent_texts = {}, {}, 0
        self.files_api = self.batches_api = None

    @property
    def files_(self):
        return self

    # files
    def create(self, file=None, purpose=None, input_file_id=None, endpoint=None, completion_window=None):
        if file is not None:   # files.create
            fid = f"file-{len(self.files)}"
            self.files[fid] = file.read().decode("utf-8")
            return SimpleNamespace(id=fid)
        bid = f"batch-{len(self.batches)}"   # batches.create
        self.batches[bid] = {"input": input_file_id, "polls": 0}
        return SimpleNamespace(id=bid)

    def content(self, fid):
        return SimpleNamespace(text=self.files[fid])

    def retrieve(self, bid):
        b = self.batches[bid]
        b["polls"] += 1
        if b["polls"] < 2:
            return SimpleNamespace(status="in_progress", output_file_id=None)
        if bid == "batch-0":
            return SimpleNamespace(status="expired", output_file_id=None)
        if "output" not in b:
            lines = []
            for i, line in enumerate(self.files[b["input"]].splitlines()):
                req = json.loads(line)
                if bid == "batch-1" and i == 0:
                    lines.append(json.dumps({"custom_id": req["custom_id"], "response": {"status_code": 500, "body": {}}}))
                    continue
                texts = req["body"]["input"]
                self.sent_texts += len(texts)
                data = [{"index": j, "embedding": base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode()}
                        for j, v in enumerate(STUB.embed(texts))]
                lines.append(json.dumps({"custom_id": req["custom_id"], "response": {"status_code": 200, "body": {"data": data}}}))
            fid = f"file-out-{bid}"
            self.files[fid] = "\n".join(lines)
            b["output"] = fid
        return SimpleNamespace(status="completed", output_file_id=b["output"])


class Client:
    def __init__(self):
        self.fake = FakeOpenAI()
        self.files = SimpleNamespace(create=self.fake.create, content=self.fake.content)
        self.batches = SimpleNamespace(create=self.fake.create, retrieve=self.fake.retrieve)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    name = "maia_vectors_test_" + uuid.uuid4().hex[:8]
    with psycopg.connect(ADMIN, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    url = ADMIN.rsplit("/", 1)[0] + "/" + name
    r = subprocess.run([sys.executable, str(MIGRATE)], env={**os.environ, "DATABASE_URL": url}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    load.run(url, {BUGALHO}, None)   # the texts, no vectors (--embed none)
    yield url
    with psycopg.connect(ADMIN, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def missing(url):
    with psycopg.connect(url) as conn:
        return {t: conn.execute(f"SELECT count(*) FROM {t} WHERE embedding IS NULL").fetchone()[0] for t in V.TABLES}


def has_index(url):
    with psycopg.connect(url) as conn:
        return bool(conn.execute("SELECT 1 FROM pg_indexes WHERE indexname = 'comments_meaning'").fetchone())


def test_cut_long_texts():
    enc = V.encoder()
    text, n = V.cut("word " * 20_000, enc)
    assert n == V.MAX_TOKENS and len(enc.encode(text)) <= V.MAX_TOKENS
    assert V.cut("short", enc) == ("short", 1)


def test_vector_run(db, tmp_path, monkeypatch):
    monkeypatch.setattr(V, "BATCH_TEXTS", 400)
    monkeypatch.setattr(V, "REQUEST_INPUTS", 50)
    monkeypatch.setattr(V, "MANY_ROWS", 100)   # the small sample takes the big-table path: index dropped, rebuilt
    before = missing(db)
    assert before["comments"] > 500 and before["cards"] > 0
    work, cache = V.Work(tmp_path / "run"), V.Cache(tmp_path / "vectors.sqlite")
    todo, tokens = V.plan(db, work, cache, say=lambda *_: None)
    distinct = work.count()[0]
    assert todo == distinct and tokens > 0   # nothing cached yet: every distinct text to embed
    client = Client()
    V.run(db, client, work, cache, say=lambda *_: None, max_in_flight=2, poll=0)
    assert missing(db) == {t: 0 for t in V.TABLES}   # every vector filled
    assert has_index(db)                            # the comments' index rebuilt
    assert client.fake.sent_texts == distinct        # each distinct text paid once, the expired batch and the failed request retried
    # the stored vector is the text's own (as the stub gives it), at half precision
    with psycopg.connect(db) as conn:
        text, vec = conn.execute("SELECT text_en, embedding::text FROM comments LIMIT 1").fetchone()
    stored = np.array([float(x) for x in vec.strip("[]").split(",")])
    assert np.allclose(stored, STUB.embed([text])[0], atol=2e-3)
    # wiped and planned again: everything comes from the cache, nothing sent
    with psycopg.connect(db, autocommit=True) as conn:
        conn.execute("UPDATE comments SET embedding = NULL WHERE mep_id = %s", (BUGALHO,))
    work2 = V.Work(tmp_path / "run2")
    todo2, _ = V.plan(db, work2, cache, say=lambda *_: None)
    assert todo2 == 0 and work2.count("cached")[0] > 0
    V.run(db, Client(), work2, cache, say=lambda *_: None, poll=0)
    assert missing(db)["comments"] == 0
