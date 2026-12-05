"""Writes the readers' rows into maia-db: for the MEPs in scope (or everyone), in ONE transaction, so a reader never sees
half an MEP. Two ways:
  replace (write):      every row of the scope deleted and written again (the first load of a database).
  delta (write_delta):  only what changed: new rows inserted, changed rows updated, rows gone from the source deleted;
                        unchanged rows are not touched and keep their vectors. Every written row gets its vector in the
                        same write (through the cache: only texts never embedded are paid for), so a search never meets a
                        row without one; on Cloud SQL the update runs while MAIA answers (1 Dec 2026).
Checks run before anything is written; every run is recorded in ingest_runs."""
import json
import math
import time

from . import gate
from .embed import CachedOnly, NotInCache
from datetime import date, datetime

import pandas as pd
import psycopg

from . import platform_cards as PC
from . import sources as S
from .config import FORBIDDEN_COLUMNS
from .embed import vector_literal

# table -> (reader, primary key, the text column to embed or None). Order matters: member_states and members first.
TABLES = {
    "member_states": (S.member_states, ["code"], None),
    "members": (S.members, ["mep_id"], None),
    "member_accounts": (S.member_accounts, ["mep_id", "platform", "url"], None),
    "platform_stats": (S.platform_stats, ["mep_id", "platform", "period"], None),
    "committees": (S.committees, ["mep_id", "committee"], None),
    "posts": (S.posts, ["platform", "post_id"], None),
    "weekly_activity": (S.weekly_activity, ["mep_id", "platform", "week_start"], None),
    "evidence": (S.evidence, ["evidence_id"], None),
    "votes": (S.votes, ["vote_id", "mep_id"], None),
    "screened": (S.screened, ["mep_id"], None),
    "earlier_term": (S.earlier_term, ["record_id"], None),
    "edge_cases": (S.edge_cases, ["case_id"], None),
    "themes": (S.themes, ["theme_key"], None),
    "member_summaries": (S.member_summaries, ["mep_id"], None),
    "cards": (S.cards, ["card_id"], "text"),
    "platform_cards": (PC.platform_cards, ["card_id"], "text"),
    "platform_posts": (S.platform_posts, ["platform", "post_id"], "text_en"),
    "post_topics": (S.post_topics, ["topic_key"], "text"),
    "post_topic_posts": (S.post_topic_posts, ["platform", "post_id"], None),   # after post_topics: linked to them
    "linkedin_audience": (S.linkedin_audience, ["mep_id"], None),
    "comments": (S.comments, ["mep_id", "platform", "comment_key"], "text_en"),
    "comment_repeats": (S.comment_repeats, ["mep_id", "platform", "comment_key"], None),   # after comments: linked to them
}
NOT_UNIQUE = {"comment_repeats"}   # copies of one comment share its key (and can be the same text on the same day)
CHILDREN = [t for t in TABLES if t not in ("member_states", "members")]


class CheckFailed(RuntimeError):
    pass


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        v = v.item()
    if isinstance(v, float) and v.is_integer():   # pandas turns whole numbers with gaps into floats (57 -> 57.0)
        return int(v)
    return v


def build(scope, only=None):
    """Every table's rows for the scope, read once (only: just these tables, and what they are built from)."""
    frames = {}
    for table, (reader, _, _) in TABLES.items():
        if only and table not in only and not (table == "comments" and "comment_repeats" in only):
            continue
        if table == "posts":
            frames[table] = reader(scope, accounts=S.member_accounts(None))
        elif table == "comment_repeats":
            frames[table] = reader(scope, frames["comments"])
        else:
            frames[table] = reader(None if table == "member_states" else scope)
    return frames


def check(frames, scope):
    """Before anything is written: no personal columns, every MEP known, keys unique."""
    problems = []
    for table, frame in frames.items():
        bad = [c for c in frame.columns if any(word in c.lower() for word in FORBIDDEN_COLUMNS)]
        if bad:
            problems.append(f"{table}: columns that must never be loaded: {bad}")
        pk = TABLES[table][1]
        if table not in NOT_UNIQUE and len(frame) and frame.duplicated(pk).any():
            problems.append(f"{table}: {int(frame.duplicated(pk).sum())} rows repeat the key {pk}")
    ev = frames.get("evidence")
    if ev is not None and len(ev):
        # each evidence record is also a card (its point in cards_search): the API skips evidence already shown as a card by this id.
        # hosting/data/evidence.csv older than member_cards.jsonl gave old ids (m101-evidence1 vs 197504-evidence1, 26 Nov), and the
        # same evidence then reached the answer twice: refresh the bundle (2_dashboard/export_bundle.py) and load again
        cards = {cid for cid, _, _ in S.card_records()}
        lost = sorted(set(ev["card_id"].dropna()) - cards)
        if lost:
            problems.append(f"evidence: {len(lost)} records without their card in member_cards.jsonl (e.g. {lost[:3]}): "
                            "hosting/data/evidence.csv is older than the cards; run 2_dashboard/export_bundle.py, then load again")
    pt, links = frames.get("post_topics"), frames.get("post_topic_posts")
    if links is not None and len(links):
        if pt is None:
            problems.append("post_topic_posts: load it with post_topics (each link points at a topic)")
        elif not links["topic_key"].isin(set(pt["topic_key"])).all():
            problems.append(f"post_topic_posts: {int((~links['topic_key'].isin(set(pt['topic_key']))).sum())} links to a topic not loaded")
    if "members" not in frames:   # a load of some tables only: the MEPs already in the database are the known ones
        return _raise(problems)
    known = set(frames["members"]["mep_id"])
    for table in CHILDREN:
        f = frames.get(table)
        if f is None:
            continue
        if "mep_id" in f.columns and len(f):
            stray = set(f["mep_id"].dropna().astype(int)) - known
            if stray:
                problems.append(f"{table}: rows for MEPs not loaded: {sorted(stray)[:5]}")
    if scope is not None:
        missing = set(scope) - known
        if missing:
            problems.append(f"MEPs asked for but not in the member list: {sorted(missing)}")
    _raise(problems)


def _raise(problems):
    if problems:
        raise CheckFailed("\n".join(problems))


def _copy(cur, table, frame, columns):
    cur.execute(f"CREATE TEMP TABLE _in_{table} (LIKE {table} INCLUDING DEFAULTS) ON COMMIT DROP")
    for gen in ("tsv",):   # generated columns are filled by the real table
        if gen in columns:
            columns = [c for c in columns if c != gen]
    with cur.copy(f"COPY _in_{table} ({', '.join(columns)}) FROM STDIN") as copy:
        for row in frame[columns].itertuples(index=False, name=None):
            copy.write_row([_clean(v) for v in row])
    return columns


def write(conn, frames, scope, embedder, run_info, only=None):
    """One transaction: replace the scope's rows in every table (only: in these tables, nothing else touched); returns rows
    written per table."""
    counts = {}
    tables = [t for t in TABLES if not only or t in only]
    # the vectors first, outside the transaction (4 Dec 2026: OpenAI was called with it open)
    frames = dict(frames)
    for table in tables:
        text_col = TABLES[table][2]
        if text_col and len(frames[table]) and embedder is not None:   # (None: --embed none, the texts without vectors)
            frame = frames[table].copy()
            frame["embedding"] = [vector_literal(v) for v in embedder.embed(frame[text_col].astype(str).tolist())]
            frames[table] = frame
    with conn.transaction():
        cur = conn.cursor()
        run_id = cur.execute(
            "INSERT INTO ingest_runs (mode, scope, uploaded_by, run_by, ica_key_owner, input_hashes, status) "
            "VALUES (%s, %s, %s, %s, %s, %s, 'running') RETURNING run_id",
            ("all" if scope is None else "members", json.dumps({"mep_ids": sorted(scope) if scope else None, "tables": sorted(only) if only else None}),
             run_info.get("uploaded_by"), run_info.get("run_by"), run_info.get("ica_key_owner"),
             json.dumps(run_info.get("input_hashes", {})))).fetchone()[0]
        ids = sorted(scope) if scope is not None else None
        # children of the MEPs in scope go first (they point at members)
        for table in reversed([t for t in CHILDREN if t in tables]):
            if table == "edge_cases":
                cur.execute("DELETE FROM edge_cases WHERE mep_id IS NULL OR mep_id = ANY(%s)" if ids else "DELETE FROM edge_cases",
                            (ids,) if ids else None)
            elif ids is None:
                cur.execute(f"DELETE FROM {table}")
            else:
                cur.execute(f"DELETE FROM {table} WHERE mep_id = ANY(%s)", (ids,))
        for table in tables:
            frame = frames[table].copy()
            reader, pk, text_col = TABLES[table]
            columns = list(frame.columns)
            columns = _copy(cur, table, frame, columns)
            if table in ("member_states", "members"):   # kept rows elsewhere point at these: update in place
                sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c not in pk)
                cur.execute(f"INSERT INTO {table} ({', '.join(columns)}) SELECT {', '.join(columns)} FROM _in_{table} "
                            f"ON CONFLICT ({', '.join(pk)}) DO UPDATE SET {sets}")
            else:   # a post that moved between MEPs (same key) is replaced too
                cur.execute(f"DELETE FROM {table} t USING _in_{table} i WHERE " + " AND ".join(f"t.{k} = i.{k}" for k in pk))
                cur.execute(f"INSERT INTO {table} ({', '.join(columns)}) SELECT {', '.join(columns)} FROM _in_{table}")
            counts[table] = len(frame)
        # per-day comment counts by theme (maia-db 009, KAI's comment_days), from the comments just written
        if "comments" in tables:
            cur.execute("DELETE FROM comment_days" + (" WHERE mep_id = ANY(%s)" if ids else ""), (ids,) if ids else None)
            cur.execute("INSERT INTO comment_days (mep_id, platform, theme_key, day, comments) "
                        "SELECT mep_id, platform, theme_key, (commented_at AT TIME ZONE 'UTC')::date, count(*) FROM comments "
                        "WHERE theme_key IS NOT NULL AND commented_at IS NOT NULL" + (" AND mep_id = ANY(%s)" if ids else "")
                        + " GROUP BY 1, 2, 3, 4", (ids,) if ids else None)
            counts["comment_days"] = cur.rowcount
        if ids is None and not only:   # a full load: MEPs no longer in the list go
            cur.execute("DELETE FROM members WHERE NOT (mep_id = ANY(%s))", (sorted(set(frames["members"]["mep_id"])),))
        searchable = [t for t in tables if t in gate.SEARCHABLE]
        if embedder is None and searchable:
            # loaded without vectors (a first load: the Batch API adds them at half price): not done until `vectors apply` has
            # filled them and passed the gate, so build_info (the latest done run) doesn't move (4 Dec 2026)
            status = "vectors_pending"
        else:
            counts["vector_gate"] = gate.require(cur, ids, searchable) if searchable else {}
            status = "done"
        cur.execute("UPDATE ingest_runs SET finished_at = clock_timestamp(), status = %s, row_counts = %s WHERE run_id = %s",
                    (status, json.dumps(counts), run_id))
    return run_id, counts


def prune(database_url, keep):
    """After a full load in batches: MEPs no longer in the member list go, with everything that points at them (as a single
    full load does). Returns how many went."""
    with psycopg.connect(database_url) as conn, conn.transaction():
        cur = conn.cursor()
        gone = [r[0] for r in cur.execute("SELECT mep_id FROM members WHERE NOT (mep_id = ANY(%s))", (sorted(keep),))]
        if gone:
            for table in list(reversed(CHILDREN)) + ["comment_days"]:
                cur.execute(f"DELETE FROM {table} WHERE mep_id = ANY(%s)", (gone,))
            cur.execute("DELETE FROM members WHERE mep_id = ANY(%s)", (gone,))
    return len(gone)


# ---------------------------------------------------------------------------------------------------------------------------
# the delta load (1 Dec 2026): a reload rewrote every row of the scope with no vector (370k unchanged posts lost theirs so that
# 105k new ones could go in, and searches missed them for hours until the vectors run). ARIA's two ideas (vectors travel with
# the rows; one transaction) plus a row-by-row comparison, since MAIA's units are 344k posts and 12M comments, not documents
REPLACED = NOT_UNIQUE   # no row key: replaced in the scope as before (no vectors; post deliveries don't touch them)
GENERATED = ("tsv",)    # filled by the table itself: never compared, never written
DELETE_SHARE, DELETE_MIN = 0.2, 50   # a delta deleting more than this share of a table's rows in the scope stops (a broken source)


class TooManyDeletes(CheckFailed):
    pass


def _scope_sql(table, ids, columns, alias="t"):
    """Which of the table's rows the run covers: the scope's MEPs, everything with --all; None when the table has no MEP
    column and the run covers only some MEPs (its rows can't be told apart: never deleted)."""
    if ids is None:
        return "TRUE", []
    if table == "edge_cases":
        return f"({alias}.mep_id IS NULL OR {alias}.mep_id = ANY(%s))", [ids]
    if "mep_id" in columns:
        return f"{alias}.mep_id = ANY(%s)", [ids]
    return None, []


def write_delta(conn, frames, scope, embedder, run_info, only=None, check=False, allow_deletes=False, yes_cost=False, say=print):
    """One transaction: per table, insert the new rows, update the changed ones, delete the scope's rows the source no longer
    has; unchanged rows untouched. check=True: everything is compared and counted, nothing is written (the transaction is
    rolled back) and no vector is bought. Returns (run_id or None, counts per table)."""
    counts, ids = {}, (sorted(scope) if scope is not None else None)
    tables = [t for t in TABLES if (not only or t in only) and t in frames]
    staged = {}
    with conn.transaction():
        cur = conn.cursor()
        # 1. stage every table and work out what differs (nothing written to the real tables yet)
        for table in tables:
            frame = frames[table]
            pk, text_col = TABLES[table][1], TABLES[table][2]
            if table in ("member_states", "members") or table in REPLACED:
                continue
            columns = _copy(cur, table, frame.copy(), list(frame.columns))
            # an index on the key and fresh statistics: without them every comparison read the staged rows once per table row
            # (posts, 500k: 22 minutes for one count, 1 Dec 2026); with them it is a join
            cur.execute(f"CREATE INDEX ON _in_{table} ({', '.join(pk)})")
            cur.execute(f"ANALYZE _in_{table}")
            match = " AND ".join(f"t.{k} = i.{k}" for k in pk)
            cmp = [c for c in columns if c not in pk and c not in GENERATED and c != "embedding"]
            differs = f"({', '.join('t.' + c for c in cmp)}) IS DISTINCT FROM ({', '.join('i.' + c for c in cmp)})" if cmp else "FALSE"
            where, wparams = _scope_sql(table, ids, frame.columns)
            row = cur.execute(
                f"SELECT count(*) FILTER (WHERE t.{pk[0]} IS NULL) AS ins, "
                f"count(*) FILTER (WHERE t.{pk[0]} IS NOT NULL AND {differs}) AS upd, "
                + (f"count(*) FILTER (WHERE t.{pk[0]} IS NOT NULL AND t.{text_col} IS DISTINCT FROM i.{text_col}) " if text_col else "0 ")
                + f"AS txt, count(*) FILTER (WHERE t.{pk[0]} IS NOT NULL) AS matched "
                f"FROM _in_{table} i LEFT JOIN {table} t ON {match}").fetchone()
            inserted, updated, text_changed, matched = row
            deleted, in_scope = 0, 0
            if where:
                deleted, in_scope = cur.execute(
                    f"SELECT count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM _in_{table} i WHERE {match})), count(*) "
                    f"FROM {table} t WHERE {where}", wparams).fetchone()
            c = {"inserted": inserted, "updated": updated, "text_changed": text_changed, "deleted": deleted,
                 "unchanged": matched - updated, "vectors_needed": 0, "vectors_new": 0}
            if deleted > max(DELETE_MIN, DELETE_SHARE * in_scope) and not allow_deletes:
                c["stopped"] = f"would delete {deleted:,} of {in_scope:,} rows in the scope"
            # the texts that need a vector: new rows, rows whose text changed, and rows that have none (an old gap: before
            # 4 Dec 2026 a delta never filled those, and the row stayed out of every search)
            if text_col:
                keys_texts = cur.execute(
                    f"SELECT {', '.join('i.' + k for k in pk)}, i.{text_col} FROM _in_{table} i LEFT JOIN {table} t ON {match} "
                    f"WHERE t.{pk[0]} IS NULL OR t.{text_col} IS DISTINCT FROM i.{text_col} OR t.embedding IS NULL").fetchall()
                c["vectors_needed"] = len(keys_texts)
                c["gaps_filled"] = cur.execute(
                    f"SELECT count(*) FROM _in_{table} i JOIN {table} t ON {match} "
                    f"WHERE t.embedding IS NULL AND t.{text_col} IS NOT DISTINCT FROM i.{text_col}").fetchone()[0]
                if embedder is not None and hasattr(embedder, "uncached"):
                    c["vectors_new"] = len(embedder.uncached([str(r[-1]) for r in keys_texts]))
                staged[table] = keys_texts
            counts[table] = c
            staged.setdefault(table, [])
            staged[table + "/meta"] = (columns, match, cmp, differs, where, wparams)
        stopped = {t: c["stopped"] for t, c in counts.items() if c.get("stopped")}
        new_texts = sum(c["vectors_new"] for c in counts.values())
        if check:
            raise _Rollback(counts, [str(r[-1]) for t in tables for r in staged.get(t) or []])
        if stopped:
            raise TooManyDeletes("; ".join(f"{t}: {why}" for t, why in stopped.items())
                                 + ". A source file may be broken; if the deletions are right, run again with --allow-deletes")
        if new_texts and not yes_cost:
            raise CheckFailed(f"{new_texts:,} texts have no vector yet (paid on the OpenAI account; the rest come from the "
                              "cache): run again with --yes-cost")
        run_id = cur.execute(
            "INSERT INTO ingest_runs (mode, scope, uploaded_by, run_by, ica_key_owner, input_hashes, status) "
            "VALUES (%s, %s, %s, %s, %s, %s, 'running') RETURNING run_id",
            ("delta", json.dumps({"mep_ids": ids, "tables": sorted(only) if only else None}),
             run_info.get("uploaded_by"), run_info.get("run_by"), run_info.get("ica_key_owner"),
             json.dumps(run_info.get("input_hashes", {})))).fetchone()[0]
        # 2. the vectors of the texts that need one, into the staged rows (cache first, then OpenAI)
        for table in tables:
            keys_texts = staged.get(table) or []
            if not keys_texts or embedder is None:
                continue
            pk = TABLES[table][1]
            vectors = embedder.embed([str(r[-1]) for r in keys_texts])
            cur.execute(f"CREATE TEMP TABLE _vec_{table} ON COMMIT DROP AS SELECT {', '.join(pk)}, embedding FROM _in_{table} WITH NO DATA")
            with cur.copy(f"COPY _vec_{table} ({', '.join(pk)}, embedding) FROM STDIN") as copy:
                for r, v in zip(keys_texts, vectors):
                    copy.write_row([_clean(x) for x in r[:-1]] + [vector_literal(v)])
            cur.execute(f"UPDATE _in_{table} i SET embedding = v.embedding FROM _vec_{table} v WHERE "
                        + " AND ".join(f"i.{k} = v.{k}" for k in pk))
        # 3. deletions, children first (a topic's links go with it: ON DELETE CASCADE)
        for table in reversed(tables):
            meta = staged.get(table + "/meta")
            if meta and meta[4]:
                columns, match, cmp, differs, where, wparams = meta
                cur.execute(f"DELETE FROM {table} t WHERE {where} AND NOT EXISTS (SELECT 1 FROM _in_{table} i WHERE {match})", wparams)
        # 4. updates and insertions, parents first
        for table in tables:
            frame, pk, text_col = frames[table], TABLES[table][1], TABLES[table][2]
            if table in ("member_states", "members"):   # kept rows elsewhere point at these: update in place, only if changed
                columns = _copy(cur, table, frame.copy(), list(frame.columns))
                sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c not in pk)
                same = " AND ".join(f"{table}.{c} IS NOT DISTINCT FROM EXCLUDED.{c}" for c in columns if c not in pk) or "TRUE"
                written = cur.execute(f"INSERT INTO {table} ({', '.join(columns)}) SELECT {', '.join(columns)} FROM _in_{table} "
                                      f"ON CONFLICT ({', '.join(pk)}) DO UPDATE SET {sets} WHERE NOT ({same})").rowcount
                counts[table] = {"written": written, "of": len(frame)}
                continue
            if table in REPLACED:   # no row key: the scope's rows replaced, as before
                where, wparams = _scope_sql(table, ids, frame.columns)
                cur.execute(f"DELETE FROM {table} t WHERE {where or 'FALSE'}", wparams)
                columns = _copy(cur, table, frame.copy(), list(frame.columns))
                cur.execute(f"INSERT INTO {table} ({', '.join(columns)}) SELECT {', '.join(columns)} FROM _in_{table}")
                counts[table] = {"replaced": len(frame)}
                continue
            columns, match, cmp, differs, where, wparams = staged[table + "/meta"]
            if cmp:
                keep_vector = (f", embedding = CASE WHEN t.{text_col} IS DISTINCT FROM i.{text_col} THEN i.embedding ELSE t.embedding END"
                               if text_col else "")
                cur.execute(f"UPDATE {table} t SET {', '.join(f'{c} = i.{c}' for c in cmp)}{keep_vector} FROM _in_{table} i "
                            f"WHERE {match} AND {differs}")
            cols = columns + (["embedding"] if text_col and "embedding" not in columns else [])
            cur.execute(f"INSERT INTO {table} ({', '.join(cols)}) SELECT {', '.join('i.' + c for c in cols)} FROM _in_{table} i "
                        f"WHERE NOT EXISTS (SELECT 1 FROM {table} t WHERE {match})")
            if text_col:   # old gaps: an unchanged row that had no vector gets the one just made
                cur.execute(f"UPDATE {table} t SET embedding = i.embedding FROM _in_{table} i "
                            f"WHERE {match} AND t.embedding IS NULL AND i.embedding IS NOT NULL")
        if "comments" in tables:   # per-day counts by theme, from the comments as they now are (as write)
            cur.execute("DELETE FROM comment_days" + (" WHERE mep_id = ANY(%s)" if ids else ""), (ids,) if ids else None)
            cur.execute("INSERT INTO comment_days (mep_id, platform, theme_key, day, comments) "
                        "SELECT mep_id, platform, theme_key, (commented_at AT TIME ZONE 'UTC')::date, count(*) FROM comments "
                        "WHERE theme_key IS NOT NULL AND commented_at IS NOT NULL" + (" AND mep_id = ANY(%s)" if ids else "")
                        + " GROUP BY 1, 2, 3, 4", (ids,) if ids else None)
        # the gate, inside the transaction: any gap and the whole change rolls back (4 Dec 2026)
        searchable = [t for t in tables if t in gate.SEARCHABLE]
        counts["vector_gate"] = gate.require(cur, ids, searchable) if searchable else {}
        cur.execute("UPDATE ingest_runs SET finished_at = clock_timestamp(), status = 'done', row_counts = %s WHERE run_id = %s",
                    (json.dumps(counts), run_id))
    return run_id, counts


class _Rollback(Exception):
    """check=True: leave the transaction with nothing written (an exception rolls it back), carrying the counts out, and the
    texts that need a vector (load.run makes them before the write transaction). (Not psycopg.Rollback: the transaction block
    swallows that one, and the code after it would run.)"""
    def __init__(self, counts, texts=None):
        super().__init__()
        self.counts = counts
        self.texts = texts or []


def run(database_url, scope, embedder, run_info=None, check_only=False, only=None, delta=False, allow_deletes=False,
        yes_cost=False):
    started = time.time()
    if only and "post_topics" in only:   # the links point at the topics: they are replaced with them
        only = set(only) | {"post_topic_posts"}
    frames = build(scope, only)
    check(frames, scope)
    summary = {t: len(f) for t, f in frames.items() if not only or t in only}
    if delta:   # compared with the database: --check needs it too (nothing is written then)
        if not check_only and embedder is None:
            raise CheckFailed("a delta writes searchable rows: it needs vectors (--embed openai; stub only on a test database)")
        with psycopg.connect(database_url) as conn:
            try:   # phase A: compare, count and collect the texts that need a vector; nothing written
                write_delta(conn, frames, scope, embedder, run_info or {}, only, check=True, allow_deletes=allow_deletes,
                            yes_cost=yes_cost)
            except _Rollback as r:
                if check_only:
                    return None, r.counts, time.time() - started
                counts, texts = r.counts, r.texts
            stopped = {t: c["stopped"] for t, c in counts.items() if c.get("stopped")}
            if stopped:
                raise TooManyDeletes("; ".join(f"{t}: {why}" for t, why in stopped.items())
                                     + ". A source file may be broken; if the deletions are right, run again with --allow-deletes")
            new = sum(c.get("vectors_new", 0) for c in counts.values())
            if new and not yes_cost:
                raise CheckFailed(f"{new:,} texts have no vector yet (paid on the OpenAI account; the rest come from the cache): run "
                                  "again with --yes-cost")
            if texts and embedder is not None:
                embedder.embed(texts)   # outside any transaction: fills the cache (paid only for texts never embedded)
            inside = CachedOnly(embedder) if hasattr(embedder, "uncached") else embedder
            try:   # phase B: the write, vectors only from the cache, the gate before done
                run_id, counts = write_delta(conn, frames, scope, inside, run_info or {}, only, check=False,
                                             allow_deletes=allow_deletes, yes_cost=True)
            except (CheckFailed, gate.GateFailed, NotInCache) as e:
                _record_failure(conn, "delta", scope, only, run_info or {}, e)
                raise
        return run_id, counts, time.time() - started
    if check_only:
        return None, summary, time.time() - started
    with psycopg.connect(database_url) as conn:
        try:
            run_id, counts = write(conn, frames, scope, embedder, run_info or {}, only)
        except (CheckFailed, gate.GateFailed) as e:
            _record_failure(conn, "all" if scope is None else "members", scope, only, run_info or {}, e)
            raise
    return run_id, counts, time.time() - started


def _record_failure(conn, mode, scope, only, run_info, error):
    """A failed run, recorded in its own short transaction (its own record was rolled back with the change)."""
    try:
        with conn.transaction():
            conn.execute("INSERT INTO ingest_runs (mode, scope, uploaded_by, run_by, ica_key_owner, input_hashes, status, finished_at, "
                         "row_counts) VALUES (%s, %s, %s, %s, %s, %s, 'failed', clock_timestamp(), %s)",
                         (mode, json.dumps({"mep_ids": sorted(scope) if scope else None, "tables": sorted(only) if only else None}),
                          run_info.get("uploaded_by"), run_info.get("run_by"), run_info.get("ica_key_owner"),
                          json.dumps(run_info.get("input_hashes", {})), json.dumps({"error": str(error)[:2000]})))
    except Exception:   # noqa: BLE001 - recording must never hide the failure itself
        pass
