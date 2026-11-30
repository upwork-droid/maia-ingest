"""Writes the readers' rows into maia-db: for the MEPs in scope (or everyone), every table replaced in ONE transaction,
so a reader never sees half an MEP. Searchable texts get their vectors on the way (through the cache). Checks run before
anything is written; every run is recorded in ingest_runs."""
import json
import math
import time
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
            if text_col and len(frame) and embedder is not None:   # (None: --embed none, the texts without vectors)
                frame["embedding"] = [vector_literal(v) for v in embedder.embed(frame[text_col].astype(str).tolist())]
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
        cur.execute("UPDATE ingest_runs SET finished_at = clock_timestamp(), status = 'done', row_counts = %s WHERE run_id = %s",
                    (json.dumps(counts), run_id))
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


def run(database_url, scope, embedder, run_info=None, check_only=False, only=None):
    started = time.time()
    if only and "post_topics" in only:   # the links point at the topics: they are replaced with them
        only = set(only) | {"post_topic_posts"}
    frames = build(scope, only)
    check(frames, scope)
    summary = {t: len(f) for t, f in frames.items() if not only or t in only}
    if check_only:
        return None, summary, time.time() - started
    with psycopg.connect(database_url) as conn:
        run_id, counts = write(conn, frames, scope, embedder, run_info or {}, only)
    return run_id, counts, time.time() - started
