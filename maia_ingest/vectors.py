"""The vectors: fills every missing one (embedding IS NULL) in the searchable tables through OpenAI's Batch API (half the price of
the normal API; results within 24 h, usually much sooner). Resumable, and nothing is ever paid twice: every vector bought goes
into the local cache (~/.cache/maia/vectors.sqlite, the one the loader uses), and a text already there is free.

  export DATABASE_URL=postgresql://postgres:...@host/maia          (the database's owner: the comments' index is dropped and rebuilt)
  python -m maia_ingest.vectors plan                 what is missing, how many tokens, what it costs; free, writes nothing to OpenAI
  python -m maia_ingest.vectors run --yes-cost       submit, wait, download, write; stop any time (Ctrl-C), run again to carry on
  python -m maia_ingest.vectors apply                write the vectors already in the cache into the tables (run does this at the end)

How: each DISTINCT text is embedded once (a comment repeated 300 times is paid once); a text longer than the model takes is cut
to MAX_TOKENS first (a handful of very long comments). Requests of up to REQUEST_INPUTS texts go into batch files of up to
BATCH_TEXTS texts, MAX_IN_FLIGHT at a time (OpenAI limits how many tokens can wait at once). A failed or expired batch, or a
request inside one, goes back on the list. The work list lives in the run folder (~/.cache/maia/vector_runs/<database>/).
Writing 12M vectors: the comments' vector index is dropped first and built once at the end (keeping it would rebuild it row by
row), and the vectors go in by binary COPY (as text they would be 12 billion numbers to print).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np
import psycopg

from .config import EMBED_DIMS, EMBED_MODEL, VECTOR_CACHE
from .embed import text_hash

MAX_TOKENS = 8000            # the model takes 8,191 tokens per text
REQUEST_INPUTS = 100         # texts per request (the API takes up to 2,048)
REQUEST_TOKENS = 200_000     # and at most this many tokens per request (the API's limit is 300,000)
BATCH_TEXTS = 50_000         # texts per batch file (its download is ~280 MB)
MAX_IN_FLIGHT = 4            # batches waiting at once
POLL_SECONDS = 60
MANY_ROWS = 200_000          # more missing vectors than this in a table: its vector index is dropped and built once at the end
PRICE_BATCH, PRICE_STANDARD = 0.065, 0.13   # USD per 1M tokens, text-embedding-3-large (Batch API = half)
# table -> its text column. Every row whose vector is missing is filled; rows are matched to their text by md5(text)
TABLES = {"cards": "text", "platform_cards": "text", "platform_posts": "text_en", "comments": "text_en"}
BIG = {"comments": ("comments_meaning", "CREATE INDEX comments_meaning ON comments USING hnsw "
                                        "((binary_quantize(embedding)::bit(1024)) bit_hamming_ops)")}   # (005_comments.sql)


def encoder():
    import tiktoken
    return tiktoken.encoding_for_model(EMBED_MODEL)


def cut(text, enc):
    """-> (the text the model gets, its tokens): cut to MAX_TOKENS when longer."""
    toks = enc.encode(text, disallowed_special=())
    return (text, len(toks)) if len(toks) <= MAX_TOKENS else (enc.decode(toks[:MAX_TOKENS]), MAX_TOKENS)


class Work:
    """The run's work list (sqlite in the run folder): every distinct missing text, the batches sent, what came back."""

    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.db = sqlite3.connect(folder / "work.sqlite")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS texts (h TEXT PRIMARY KEY, ckey TEXT, body TEXT, tokens INTEGER, status TEXT DEFAULT 'todo', batch TEXT);
            CREATE INDEX IF NOT EXISTS texts_status ON texts (status);
            CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, file TEXT, texts INTEGER, tokens INTEGER, status TEXT, at REAL);
            CREATE TABLE IF NOT EXISTS requests (custom_id TEXT PRIMARY KEY, batch TEXT, hashes TEXT);""")

    def count(self, status=None):
        q = "SELECT count(*), coalesce(sum(tokens), 0) FROM texts" + (" WHERE status = ?" if status else "")
        return self.db.execute(q, (status,) if status else ()).fetchone()


class Cache:
    """The local vector cache shared with the loader (embed.OpenAIEmbedder): text_hash -> 1,024 half floats."""

    def __init__(self, path=VECTOR_CACHE):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, v BLOB NOT NULL)")

    def has(self, keys):
        out = set()
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            out |= {r[0] for r in self.db.execute(f"SELECT key FROM vectors WHERE key IN ({','.join('?' * len(chunk))})", chunk)}
        return out

    def get(self, keys):
        out = {}
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            out.update(self.db.execute(f"SELECT key, v FROM vectors WHERE key IN ({','.join('?' * len(chunk))})", chunk))
        return out

    def put(self, rows):
        self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", rows)
        self.db.commit()


def run_folder(url):
    name = psycopg.conninfo.conninfo_to_dict(url).get("dbname", "maia")
    host = psycopg.conninfo.conninfo_to_dict(url).get("host", "local")
    return Path(os.getenv("MAIA_VECTOR_RUNS", "~/.cache/maia/vector_runs")).expanduser() / f"{host}_{name}"


# ---------------------------------------------------------------- plan: what is missing, and what it costs
def plan(url, work, cache, say=print):
    """Every distinct text whose vector is missing, into the work list; cached ones marked; tokens counted (cut if too long)."""
    enc = encoder()
    with psycopg.connect(url) as conn:
        for table, col in TABLES.items():
            n = 0
            with conn.cursor(name=f"plan_{table}") as cur:   # a server-side cursor: millions of rows, a little at a time
                cur.itersize = 20_000
                cur.execute(f"SELECT DISTINCT md5({col}), {col} FROM {table} WHERE embedding IS NULL")
                rows = []
                for h, text in cur:
                    rows.append((h, text))
                    if len(rows) >= 20_000:
                        n += _add(work, cache, enc, rows)
                        rows = []
                n += _add(work, cache, enc, rows)
            say(f"  {table:15} {n:>12,} distinct texts without a vector")
    todo_n, todo_t = work.count("todo")
    cached_n, _ = work.count("cached")
    sent_n, _ = work.count("sent")
    say(f"to embed: {todo_n:,} texts, {todo_t / 1e6:,.1f}M tokens -> about ${todo_t / 1e6 * PRICE_BATCH:,.2f} on the OpenAI account "
        f"(Batch API; ${todo_t / 1e6 * PRICE_STANDARD:,.2f} without it); already in the cache, free: {cached_n:,}"
        + (f"; in batches already sent: {sent_n:,}" if sent_n else ""))
    return todo_n, todo_t


def _add(work, cache, enc, rows):
    if not rows:
        return 0
    known = {r[0] for r in work.db.execute(f"SELECT h FROM texts WHERE h IN ({','.join('?' * len(rows))})", [h for h, _ in rows])} \
        if len(rows) <= 900 else _known(work, [h for h, _ in rows])
    fresh = [(h, t) for h, t in rows if h not in known]
    keys = [text_hash(t) for _, t in fresh]
    cached = cache.has(keys)
    out = []
    for (h, t), k in zip(fresh, keys):
        body, tokens = cut(t, enc)
        out.append((h, k, body if k not in cached else None, tokens, "cached" if k in cached else "todo"))
    work.db.executemany("INSERT OR IGNORE INTO texts (h, ckey, body, tokens, status) VALUES (?, ?, ?, ?, ?)", out)
    work.db.commit()
    return len(rows)


def _known(work, hashes):
    out = set()
    for i in range(0, len(hashes), 900):
        chunk = hashes[i:i + 900]
        out |= {r[0] for r in work.db.execute(f"SELECT h FROM texts WHERE h IN ({','.join('?' * len(chunk))})", chunk)}
    return out


# ---------------------------------------------------------------- run: send, wait, collect
def submit(client, work):
    """The next BATCH_TEXTS texts, as one batch file of requests; -> the batch id, or None when nothing is left."""
    rows = work.db.execute("SELECT h, body, tokens FROM texts WHERE status = 'todo' LIMIT ?", (BATCH_TEXTS,)).fetchall()
    if not rows:
        return None
    n_batch = work.db.execute("SELECT count(*) FROM batches").fetchone()[0] + 1
    path = work.folder / f"batch_{n_batch:05d}.jsonl"
    requests, req, toks = [], [], 0
    for h, body, tokens in rows:
        if req and (len(req) >= REQUEST_INPUTS or toks + tokens > REQUEST_TOKENS):
            requests.append(req)
            req, toks = [], 0
        req.append((h, body))
        toks += tokens
    if req:
        requests.append(req)
    with open(path, "w", encoding="utf-8") as fh:
        for i, req in enumerate(requests):
            fh.write(json.dumps({"custom_id": f"b{n_batch}-r{i}", "method": "POST", "url": "/v1/embeddings",
                                 "body": {"model": EMBED_MODEL, "input": [b for _, b in req], "dimensions": EMBED_DIMS,
                                          "encoding_format": "base64"}}, ensure_ascii=False) + "\n")
    with open(path, "rb") as fh:
        f = client.files.create(file=fh, purpose="batch")
    b = client.batches.create(input_file_id=f.id, endpoint="/v1/embeddings", completion_window="24h")
    work.db.executemany("INSERT INTO requests VALUES (?, ?, ?)", [(f"b{n_batch}-r{i}", b.id, json.dumps([h for h, _ in req]))
                                                                  for i, req in enumerate(requests)])
    work.db.execute("INSERT INTO batches VALUES (?, ?, ?, ?, 'sent', ?)", (b.id, path.name, len(rows), sum(t for _, _, t in rows), time.time()))
    work.db.executemany("UPDATE texts SET status = 'sent', batch = ? WHERE h = ?", [(b.id, h) for h, _, _ in rows])
    work.db.commit()
    path.unlink()   # (the request file is OpenAI's now; the work list keeps what is needed)
    return b.id


def collect(client, work, cache, batch_id):
    """A finished batch: its vectors into the cache, its texts done; failed requests back on the list. -> (texts done, back)."""
    b = client.batches.retrieve(batch_id)
    if b.status in ("validating", "in_progress", "finalizing", "cancelling"):
        return None
    done = back = 0
    if b.status == "completed" and b.output_file_id:
        for line in client.files.content(b.output_file_id).text.splitlines():
            r = json.loads(line)
            hashes = json.loads(work.db.execute("SELECT hashes FROM requests WHERE custom_id = ?", (r["custom_id"],)).fetchone()[0])
            body = (r.get("response") or {}).get("body") or {}
            if (r.get("response") or {}).get("status_code") != 200 or "data" not in body:
                work.db.executemany("UPDATE texts SET status = 'todo', batch = NULL WHERE h = ?", [(h,) for h in hashes])
                back += len(hashes)
                continue
            keys = dict(work.db.execute(f"SELECT h, ckey FROM texts WHERE h IN ({','.join('?' * len(hashes))})", hashes))
            rows = []
            for d in body["data"]:
                v = np.frombuffer(base64.b64decode(d["embedding"]), dtype="<f4").astype("<f2")
                rows.append((keys[hashes[d["index"]]], v.tobytes()))
            cache.put(rows)
            work.db.executemany("UPDATE texts SET status = 'done', body = NULL WHERE h = ?", [(h,) for h in hashes])
            done += len(hashes)
    # requests missing from the output (failed inside the batch) and whole batches that failed / expired: back on the list
    left = work.db.execute("UPDATE texts SET status = 'todo', batch = NULL WHERE batch = ? AND status = 'sent'", (batch_id,)).rowcount
    back += left
    work.db.execute("UPDATE batches SET status = ? WHERE id = ?", (b.status, batch_id))
    work.db.commit()
    return done, back


def run(url, client, work, cache, say=print, max_in_flight=MAX_IN_FLIGHT, poll=POLL_SECONDS):
    """Keeps up to max_in_flight batches at OpenAI until every text is done, then writes the vectors into the tables."""
    started = time.time()
    while True:
        flying = [r[0] for r in work.db.execute("SELECT id FROM batches WHERE status = 'sent'")]
        for bid in flying:
            got = collect(client, work, cache, bid)
            if got is not None:
                say(f"  batch {bid}: {got[0]:,} vectors" + (f", {got[1]:,} back on the list" if got[1] else ""))
        flying = [r[0] for r in work.db.execute("SELECT id FROM batches WHERE status = 'sent'")]
        while len(flying) < max_in_flight:
            bid = submit(client, work)
            if not bid:
                break
            flying.append(bid)
            say(f"  sent batch {bid}")
        todo, _ = work.count("todo")
        if not flying and not todo:
            break
        done, _ = work.count("done")
        say(f"  {done:,} done · {todo:,} to send · {len(flying)} batches at OpenAI · {(time.time() - started) / 60:.0f} min", )
        time.sleep(poll)
    apply(url, work, cache, say)


# ---------------------------------------------------------------- apply: the cached vectors into the tables
def halfvec_binary(v16_le):
    """pgvector's binary halfvec: dims (int16), unused (int16), then the values as big-endian half floats."""
    return struct.pack(">hh", EMBED_DIMS, 0) + np.frombuffer(v16_le, dtype="<f2").astype(">f2").tobytes()


def apply(url, work, cache, say=print, chunk=100_000):
    """Every missing vector whose text is in the cache, written into its rows (binary COPY into a temporary table, then one UPDATE
    per chunk through a temporary md5 index). The comments' vector index is dropped first and rebuilt once at the end."""
    with psycopg.connect(url, autocommit=True) as conn:
        for table, col in TABLES.items():
            missing = conn.execute(f"SELECT count(*) FROM {table} WHERE embedding IS NULL").fetchone()[0]
            if not missing:
                continue
            many = missing > MANY_ROWS
            if many and table in BIG:
                conn.execute(f"DROP INDEX IF EXISTS {BIG[table][0]}")
            conn.execute(f"CREATE INDEX IF NOT EXISTS _md5_{table} ON {table} (md5({col})) WHERE embedding IS NULL")
            written, last = 0, ""
            while True:
                rows = work.db.execute("SELECT h, ckey FROM texts WHERE status IN ('done', 'cached') AND h > ? ORDER BY h LIMIT ?",
                                       (last, chunk)).fetchall()
                if not rows:
                    break
                last = rows[-1][0]
                vecs = cache.get([k for _, k in rows])
                with conn.transaction():
                    conn.execute("CREATE TEMP TABLE _v (h text, v halfvec(%d)) ON COMMIT DROP" % EMBED_DIMS)
                    with conn.cursor().copy("COPY _v (h, v) FROM STDIN WITH (FORMAT BINARY)") as cp:
                        cp.set_types(["text", "bytea"])   # the bytes ARE pgvector's binary halfvec (halfvec_binary)
                        for h, k in rows:
                            if k in vecs:
                                cp.write_row((h, halfvec_binary(vecs[k])))
                    written += conn.execute(f"UPDATE {table} t SET embedding = _v.v FROM _v WHERE md5(t.{col}) = _v.h "
                                            f"AND t.embedding IS NULL").rowcount
            conn.execute(f"DROP INDEX IF EXISTS _md5_{table}")
            if many and table in BIG:
                say(f"  {table}: rebuilding its vector index (once, for all rows)…")
                conn.execute("SET maintenance_work_mem = '2GB'")
                conn.execute(BIG[table][1].replace("CREATE INDEX", "CREATE INDEX IF NOT EXISTS"))
            left = conn.execute(f"SELECT count(*) FROM {table} WHERE embedding IS NULL").fetchone()[0]
            say(f"  {table:15} {written:>12,} rows got their vector" + (f"; {left:,} still without one" if left else ""))
        conn.execute("ANALYZE")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 2)[2])
    ap.add_argument("action", choices=["plan", "run", "apply"])
    ap.add_argument("--yes-cost", action="store_true", help="run: go on after the cost is shown")
    ap.add_argument("--max-in-flight", type=int, default=MAX_IN_FLIGHT)
    a = ap.parse_args()
    url = os.getenv("DATABASE_URL") or sys.exit("set DATABASE_URL (the database owner's connection)")
    work, cache = Work(run_folder(url)), Cache()
    if a.action == "apply":
        apply(url, work, cache)
        return
    todo_n, todo_t = plan(url, work, cache)
    if a.action == "plan":
        return
    if todo_n and not a.yes_cost:
        sys.exit("add --yes-cost to send them")
    from openai import OpenAI
    run(url, OpenAI(), work, cache, max_in_flight=a.max_in_flight)


if __name__ == "__main__":
    main()
