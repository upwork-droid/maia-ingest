"""The vectors: fills every missing one (embedding IS NULL) in the searchable tables through OpenAI's Batch API (half the price of
the normal API; results within 24 h, usually much sooner). Resumable, and nothing is ever paid twice: every vector bought goes
into the local cache (~/.cache/maia/vectors.sqlite, the one the loader uses), and a text already there is free.

  export DATABASE_URL=postgresql://postgres:...@host/maia          (the database's owner: the comments' index is dropped and rebuilt)
  python -m maia_ingest.vectors plan                 what is missing, how many tokens, what it costs; free, writes nothing to OpenAI
  python -m maia_ingest.vectors run --yes-cost       submit, wait, download, write; stop any time (Ctrl-C), run again to carry on
  python -m maia_ingest.vectors apply                write the vectors already in the cache into the tables (run does this at the end)
  python -m maia_ingest.vectors direct --yes-cost    the texts not sent yet through the NORMAL embeddings API instead (twice the
                                                     price, but at once: DIRECT_TPM tokens a minute); stop `run` first, then run it
                                                     again afterwards to collect the batches still at OpenAI and write everything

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
MAX_IN_FLIGHT = 4            # batches waiting at once (--max-in-flight); lowered by itself when OpenAI's queue limit is reached
POLL_SECONDS = 60
DIRECT_TPM = 6_000_000       # direct: tokens a minute, under the account's limit (x-ratelimit-limit-tokens: 10M on researchtoolpro)
DIRECT_PARALLEL = 16         # direct: requests at once
FEW_MISSING = 2_000_000      # apply: up to this many rows to fill, only their vectors are looked up; more: one pass over the cache
MANY_ROWS = 200_000          # more missing vectors than this in a table: its vector index is dropped and built once at the end
PRICE_BATCH, PRICE_STANDARD = 0.065, 0.13   # USD per 1M tokens, text-embedding-3-large (Batch API = half)
# table -> its text column. Every row whose vector is missing is filled; rows are matched to their text by md5(text)
from .gate import SEARCHABLE  # noqa: E402  (one registry of the searchable records, 4 Dec 2026)
TABLES = {table: text_col for table, (text_col, _) in SEARCHABLE.items()}
# (a big table's secondary indexes are dropped and rebuilt by apply, from their own definitions)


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
        # WAL: someone reading the list (a progress check) never blocks the run's writes; a write waits up to 2 min, not 5 s (a
        # long count over 12M rows made `direct` stop with "database is locked", 26 Nov)
        self.db = sqlite3.connect(folder / "work.sqlite", timeout=120)
        self.db.execute("PRAGMA journal_mode=WAL")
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
        self.path = path
        self.db = sqlite3.connect(path, timeout=120)
        self.db.execute("PRAGMA journal_mode=WAL")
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


def queue_full(batch_or_error):
    """OpenAI refused a batch because too many tokens are already waiting (the account's Batch queue limit), not a real failure."""
    errors = getattr(getattr(batch_or_error, "errors", None), "data", None) or []
    text = " ".join(f"{getattr(e, 'code', '')} {getattr(e, 'message', '')}" for e in errors) or str(batch_or_error)
    return "token_limit" in text or ("enqueued" in text.lower() and "limit" in text.lower())


def collect(client, work, cache, batch_id):
    """A finished batch: its vectors into the cache, its texts done; failed requests back on the list. -> (texts done, back),
    None while it runs, or "queue full" when OpenAI refused it for the queue limit (its texts back on the list)."""
    b = client.batches.retrieve(batch_id)
    if b.status in ("validating", "in_progress", "finalizing", "cancelling"):
        return None
    done = back = 0
    # a cancelled or expired batch keeps what it finished (and OpenAI bills that part): kept too, never sent again
    if b.status in ("completed", "cancelled", "expired") and b.output_file_id:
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
    if b.status == "failed" and queue_full(b):   # refused at the door, not run (nothing paid): its texts are back on the list
        return "queue full"
    return done, back


def run(url, client, work, cache, say=print, max_in_flight=MAX_IN_FLIGHT, poll=POLL_SECONDS):
    """Keeps up to max_in_flight batches at OpenAI until every text is done, then writes the vectors into the tables."""
    started, cap = time.time(), max_in_flight
    while True:
        flying = [r[0] for r in work.db.execute("SELECT id FROM batches WHERE status = 'sent'")]
        full = False
        for bid in flying:
            got = collect(client, work, cache, bid)
            if got == "queue full":
                full = True
            elif got is not None:
                say(f"  batch {bid}: {got[0]:,} vectors" + (f", {got[1]:,} back on the list" if got[1] else ""))
        flying = [r[0] for r in work.db.execute("SELECT id FROM batches WHERE status = 'sent'")]
        if full and flying and len(flying) < cap:
            cap = len(flying)   # what fits in the queue: held from here on (a refused batch costs nothing, but is a wasted upload)
            say(f"  OpenAI's batch queue is full: {cap} batches at once from now on")
        while len(flying) < cap:
            try:
                bid = submit(client, work)
            except Exception as e:   # noqa: BLE001 - a refusal at create time; a billing or key problem still stops the run
                if not (queue_full(e) and flying):
                    raise
                cap = len(flying)
                say(f"  OpenAI's batch queue is full: {cap} batches at once from now on")
                break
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


# ---------------------------------------------------------------- direct: the normal API, when the Batch API is too slow
def take_back_batches(client, work, cache, say=print, poll=15):
    """The batches still at OpenAI, cancelled: what each already finished goes into the cache, the rest back on the list (for
    direct). Cancelling takes OpenAI a few minutes per batch."""
    flying = [r[0] for r in work.db.execute("SELECT id FROM batches WHERE status = 'sent'")]
    for bid in flying:
        try:
            client.batches.cancel(bid)
        except Exception as e:   # noqa: BLE001 - finished meanwhile: collected below as it is
            say(f"  {bid}: not cancelled ({type(e).__name__}); collected as it is")
    while flying:
        for bid in list(flying):
            got = collect(client, work, cache, bid)
            if got is not None:
                flying.remove(bid)
                say(f"  batch {bid} taken back: {got[0]:,} vectors kept, {got[1]:,} texts back on the list" if isinstance(got, tuple)
                    else f"  batch {bid} taken back")
        if flying:
            time.sleep(poll)


def direct(client, work, cache, say=print, tpm=DIRECT_TPM, parallel=DIRECT_PARALLEL, chunk=20_000):
    """Every text still 'todo' through the normal embeddings API (twice the Batch price, answered at once), at most `tpm` tokens a
    minute. Same requests, cache and work list as the batches: a text is claimed ('direct') before it is sent and 'done' once its
    vector is in the cache, so nothing is paid twice, and a stopped run carries on where it was. Texts in batches still at OpenAI
    are left to `run`. -> (texts done, tokens)."""
    import collections
    import concurrent.futures as cf
    # claimed by a run that was stopped: those whose vector came back before it stopped are done (never paid twice), the rest todo
    claimed = work.db.execute("SELECT h, ckey FROM texts WHERE status = 'direct'").fetchall()
    have = cache.has([k for _, k in claimed])
    work.db.executemany("UPDATE texts SET status = 'done', body = NULL WHERE h = ?", [(h,) for h, k in claimed if k in have])
    work.db.execute("UPDATE texts SET status = 'todo' WHERE status = 'direct'")
    work.db.commit()
    if claimed:
        say(f"  direct: {len(claimed):,} texts were being sent when the last run stopped: {len(have):,} already back (kept), "
            f"{len(claimed) - len(have):,} to send again")
    sent_at = collections.deque()   # (time, tokens) of the last minute's requests
    n_done = n_tok = 0
    started = time.time()

    def embed(req):
        r = client.embeddings.create(model=EMBED_MODEL, input=[b for _, _, b, _ in req], dimensions=EMBED_DIMS, encoding_format="base64")
        return req, r

    with cf.ThreadPoolExecutor(parallel) as pool:
        while True:
            rows = work.db.execute("SELECT h, ckey, body, tokens FROM texts WHERE status = 'todo' LIMIT ?", (chunk,)).fetchall()
            if not rows:
                break
            work.db.executemany("UPDATE texts SET status = 'direct' WHERE h = ?", [(r[0],) for r in rows])
            work.db.commit()
            requests, req, toks = [], [], 0
            for row in rows:
                if req and (len(req) >= REQUEST_INPUTS or toks + row[3] > REQUEST_TOKENS):
                    requests.append(req)
                    req, toks = [], 0
                req.append(row)
                toks += row[3]
            if req:
                requests.append(req)
            futures = []
            for req in requests:
                need = sum(r[3] for r in req)
                while True:   # the minute's budget: wait until this request fits
                    now = time.time()
                    while sent_at and sent_at[0][0] < now - 60:
                        sent_at.popleft()
                    if sum(t for _, t in sent_at) + need <= tpm:
                        break
                    time.sleep(0.2)
                sent_at.append((time.time(), need))
                futures.append(pool.submit(embed, req))
            for f in cf.as_completed(futures):
                req, r = f.result()   # the client retries rate limits and errors itself (max_retries); anything else stops the run
                vecs = []
                for d in r.data:
                    v = np.frombuffer(base64.b64decode(d.embedding), dtype="<f4").astype("<f2")
                    vecs.append((req[d.index][1], v.tobytes()))
                cache.put(vecs)
                work.db.executemany("UPDATE texts SET status = 'done', body = NULL WHERE h = ?", [(x[0],) for x in req])
                work.db.commit()
                n_done += len(req)
                n_tok += sum(x[3] for x in req)
            left = work.count("todo")[0]
            say(f"  direct: {n_done:,} texts ({n_tok / 1e6:,.1f}M tokens, ${n_tok / 1e6 * PRICE_STANDARD:,.2f}) · {left:,} to go · "
                f"{(time.time() - started) / 60:.0f} min")
    return n_done, n_tok


# ---------------------------------------------------------------- apply: the cached vectors into the tables
def halfvec_binary(v16_le):
    """pgvector's binary halfvec: dims (int16), unused (int16), then the values as big-endian half floats."""
    return struct.pack(">hh", EMBED_DIMS, 0) + np.frombuffer(v16_le, dtype="<f2").astype(">f2").tobytes()


def apply(url, work, cache, say=print, group=25):
    """Every missing vector whose text is in the cache, written into its rows. The cache is read ONCE, in its own order (one
    sequential pass over the file, joined to the work list in SQLite), into a staging table in Postgres by binary COPY; each table
    is then filled by a join on md5(text), the big ones `group` MEPs at a time. A table with more than MANY_ROWS rows to fill has
    its secondary indexes (all but its key) dropped first and rebuilt once at the end, from their own definitions: keeping them
    would update every index row by row. (Was: each table read every cached vector in random order, 4 x 12M random reads of a
    50 GB file, and only the vector index was dropped: days instead of hours, 26 Nov.)"""
    work.db.execute("CREATE INDEX IF NOT EXISTS texts_ckey ON texts (ckey)")
    work.db.commit()
    with psycopg.connect(url, autocommit=True) as conn:
        for (name,) in conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public' AND indexname LIKE '\\_md5\\_%'").fetchall():
            conn.execute(f'DROP INDEX IF EXISTS "{name}"')   # left by the old apply
        missing = {t: conn.execute(f"SELECT count(*) FROM {t} WHERE embedding IS NULL").fetchone()[0] for t in TABLES}
        if not any(missing.values()):
            say("  every row has its vector")
            return
        conn.execute("DROP TABLE IF EXISTS _vectors")
        conn.execute(f"CREATE UNLOGGED TABLE _vectors (h text, v halfvec({EMBED_DIMS}))")
        n, t0 = 0, time.time()
        if sum(missing.values()) <= FEW_MISSING:
            # a few rows to fill (new posts, one MEP): only their vectors, looked up by hash. Staging the whole 12M cache for
            # 168k Facebook posts took ~20 min of disk work (27 Nov)
            hashes = set()
            for table, col in TABLES.items():
                if missing[table]:
                    hashes |= {r[0] for r in conn.execute(f"SELECT DISTINCT md5({col}) FROM {table} WHERE embedding IS NULL")}
            say(f"  {len(hashes):,} distinct texts to fill: their vectors from the cache ...")
            hl = sorted(hashes)
            with conn.cursor().copy("COPY _vectors (h, v) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["text", "bytea"])
                for i in range(0, len(hl), 900):
                    part = hl[i:i + 900]
                    keys = dict(work.db.execute(f"SELECT h, ckey FROM texts WHERE status IN ('done', 'cached') AND h IN "
                                                f"({','.join('?' * len(part))})", part))
                    vecs = cache.get(list(keys.values()))
                    for h, k in keys.items():
                        if k in vecs:
                            cp.write_row((h, halfvec_binary(vecs[k])))
                            n += 1
        else:
            say("  the cached vectors into a staging table (one pass over the cache) ...")
            src = sqlite3.connect(cache.path, timeout=120)
            src.execute("ATTACH DATABASE ? AS w", (str(work.folder / "work.sqlite"),))
            with conn.cursor().copy("COPY _vectors (h, v) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["text", "bytea"])   # the bytes ARE pgvector's binary halfvec (halfvec_binary)
                # CROSS JOIN keeps the cache as the outer loop: read in its own order, the work list looked up by its ckey index
                for h, v in src.execute("SELECT t.h, c.v FROM vectors c CROSS JOIN w.texts t ON t.ckey = c.key "
                                        "WHERE t.status IN ('done', 'cached')"):
                    cp.write_row((h, halfvec_binary(v)))
                    n += 1
                    if n % 1_000_000 == 0:
                        say(f"    {n:,} vectors staged · {(time.time() - t0) / 60:.0f} min")
            src.close()
        say(f"  {n:,} vectors staged; indexing them ...")
        conn.execute("CREATE INDEX _vectors_h ON _vectors (h)")
        conn.execute("ANALYZE _vectors")
        conn.execute("SET maintenance_work_mem = '1GB'")   # each index build; the local container has 2 GB of shared memory
        for table, col in TABLES.items():
            if not missing[table]:
                continue
            rebuild = []
            if missing[table] > MANY_ROWS:
                rebuild = conn.execute(
                    "SELECT i.indexname, i.indexdef FROM pg_indexes i WHERE i.schemaname = 'public' AND i.tablename = %s "
                    "AND NOT EXISTS (SELECT 1 FROM pg_constraint c WHERE c.conname = i.indexname)", (table,)).fetchall()
                for name, _ in rebuild:
                    conn.execute(f'DROP INDEX IF EXISTS "{name}"')
            meps = [r[0] for r in conn.execute(f"SELECT DISTINCT mep_id FROM {table} WHERE embedding IS NULL ORDER BY 1")]
            written, t0 = 0, time.time()
            for i in range(0, len(meps), group):
                written += conn.execute(f"UPDATE {table} t SET embedding = v.v FROM _vectors v WHERE t.mep_id = ANY(%s) "
                                        f"AND t.embedding IS NULL AND md5(t.{col}) = v.h", (meps[i:i + group],)).rowcount
                if rebuild and (i // group) % 5 == 4:
                    say(f"    {table}: {written:,} of {missing[table]:,} · {(time.time() - t0) / 60:.0f} min")
            for name, definition in rebuild:
                say(f"  {table}: rebuilding {name} ...")
                conn.execute(definition)
            conn.execute(f"VACUUM (ANALYZE) {table}")
            left = conn.execute(f"SELECT count(*) FROM {table} WHERE embedding IS NULL").fetchone()[0]
            say(f"  {table:15} {written:>12,} rows got their vector" + (f"; {left:,} still without one" if left else ""))
        conn.execute("DROP TABLE _vectors")
        # the gate over every searchable row (missing / wrong size: ~1 s; the norm scan only inside a run's scope, in the loader).
        # Any gap: a non-zero exit (4 Dec 2026: it printed "N still without one" and ended as a success). None: the runs loaded
        # without vectors are finished as done, with the gate's counts
        from . import gate
        counts = gate.check(conn.cursor(), norm=False)
        bad = gate.problems(counts)
        if bad:
            say("GATE FAILED, the vectors are not complete: " + "; ".join(bad))
            return False
        done = conn.execute("UPDATE ingest_runs SET status = 'done', finished_at = clock_timestamp(), "
                            "row_counts = coalesce(row_counts, '{}'::jsonb) || jsonb_build_object('vector_gate', %s::jsonb) "
                            "WHERE status = 'vectors_pending'", (json.dumps(counts),)).rowcount
        say("gate passed: every searchable row has its vector" + (f"; {done} run(s) loaded without vectors are now done" if done else ""))
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 2)[2])
    ap.add_argument("action", choices=["plan", "run", "apply", "direct"])
    ap.add_argument("--yes-cost", action="store_true", help="run: go on after the cost is shown")
    ap.add_argument("--max-in-flight", type=int, default=MAX_IN_FLIGHT)
    ap.add_argument("--tpm", type=int, default=DIRECT_TPM, help="direct: tokens a minute")
    ap.add_argument("--parallel", type=int, default=DIRECT_PARALLEL, help="direct: requests at once")
    ap.add_argument("--take-batches", action="store_true", help="direct: first cancel the batches still at OpenAI and send their texts too")
    a = ap.parse_args()
    url = os.getenv("DATABASE_URL") or sys.exit("set DATABASE_URL (the database owner's connection)")
    work, cache = Work(run_folder(url)), Cache()
    if a.action == "apply":
        if not apply(url, work, cache):
            sys.exit(1)
        return
    if a.action == "direct":   # the work list is already planned: not scanned again (12M rows)
        todo_n, todo_t = work.count("todo")
        if a.take_batches:   # at most: what the cancelled batches already finished is kept, not sent again
            sent_n, sent_t = work.count("sent")
            todo_n, todo_t = todo_n + sent_n, todo_t + sent_t
        print(f"direct: {todo_n:,} texts, {todo_t / 1e6:,.1f}M tokens through the normal API: ${todo_t / 1e6 * PRICE_STANDARD:,.2f} "
              f"(${todo_t / 1e6 * PRICE_BATCH:,.2f} through the Batch API); at {a.tpm / 1e6:g}M tokens a minute ~{todo_t / a.tpm:.0f} min")
        if todo_n and not a.yes_cost:
            sys.exit("add --yes-cost to send them")
        from openai import OpenAI
        client = OpenAI(max_retries=8)
        if a.take_batches:
            take_back_batches(client, work, cache)
        direct(client, work, cache, tpm=a.tpm, parallel=a.parallel)
        if work.count("sent")[0]:
            print("direct: done. Now `run` again: it collects the batches still at OpenAI, then writes every vector into the tables.")
        else:
            if not apply(url, work, cache):
                sys.exit(1)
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
