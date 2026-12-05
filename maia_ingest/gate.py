"""The vector gate: zero missing or incompatible vectors across the affected searchable records (4 Dec 2026).

maia-be's searches skip a row without a vector in silence (maia-be app/store.py: `embedding IS NOT NULL`), so a gap is never an
error there, only fewer results. Every path that makes rows searchable therefore runs this check and stops on any non-zero count:
the loader inside its transaction, before a run is `done` (load.write / write_delta); `vectors apply` at its end; the Cloud scripts
after a load or a restore (`python -m maia_ingest.gate`, exit 1 on a gap). One registry of the searchable records, here, for all of
them (it was written in four places that had drifted: post_topics was missing from two).

What a run's "affected records" are: the rows of the searchable tables for the run's MEPs (every MEP when the run covers all), as
`ingest_runs.scope` records them; a superset of what was written, the stricter choice. What "incompatible" can be checked from the
database: a wrong dimension (the column type already holds 1024; checked per row as well), an all-zero or not unit-length vector
(OpenAI's are unit length: the local data's norms lie within 0.0008 of 1). Not checkable yet: which model made a vector, and whether
it was made from the row's current text (no fingerprint is stored): open decisions for the user, see NOTE_vector_gate_2026-12-04.md.
"""
import argparse
import json
import os
import sys

DIMS = 1024
NORM_TOLERANCE = 0.01   # proposed (local norms within 0.0008); the user's decision is open
CARD_KINDS = ("theme", "posts_about", "loved_for", "criticised_for", "evidence", "plenary")   # = maia-db's api.cards_search
# base table -> (its text column, the condition for the rows maia-be searches: those its api.*_search view selects)
SEARCHABLE = {
    "cards": ("text", "kind = ANY(ARRAY[" + ", ".join(f"'{k}'" for k in CARD_KINDS) + "])"),
    "platform_cards": ("text", None),
    "platform_posts": ("text_en", None),
    "post_topics": ("text", None),
    "comments": ("text_en", None),
}
VIEWS = {"cards": "cards_search", "platform_cards": "platform_cards_search", "platform_posts": "platform_posts_search",
         "post_topics": "post_topics_search", "comments": "comments_search"}


def check(cur, mep_ids=None, tables=None, norm=True):
    """{table: {records, missing, wrong_dims, bad_norm}} over the searchable rows of `tables` (all five when None) for `mep_ids`
    (every MEP when None). norm=False leaves out the norm scan (minutes over 12M comments; the missing/dims count takes ~1 s)."""
    out = {}
    for table, (_, where) in SEARCHABLE.items():
        if tables is not None and table not in tables:
            continue
        cond = [where] if where else []
        params = []
        if mep_ids is not None:
            cond.append("mep_id = ANY(%s)")
            params.append(sorted(int(i) for i in mep_ids))
        bad_norm = ("count(*) FILTER (WHERE embedding IS NOT NULL AND (l2_norm(embedding) = 0 "
                    f"OR abs(l2_norm(embedding) - 1) > {NORM_TOLERANCE}))") if norm else "0"
        row = cur.execute(
            f"SELECT count(*), count(*) FILTER (WHERE embedding IS NULL), "
            f"count(*) FILTER (WHERE embedding IS NOT NULL AND vector_dims(embedding) <> {DIMS}), {bad_norm} "
            f"FROM {table}" + (" WHERE " + " AND ".join(cond) if cond else ""), params).fetchone()
        out[table] = {"records": row[0], "missing": row[1], "wrong_dims": row[2], "bad_norm": row[3]}
    return out


def problems(counts):
    """The non-zero counts, in words (empty: the gate passes)."""
    words = {"missing": "without a vector", "wrong_dims": f"with a vector not of {DIMS} dimensions",
             "bad_norm": "with an all-zero or not unit-length vector"}
    return [f"{table}: {c[k]:,} of {c['records']:,} searchable rows {w}" for table, c in counts.items() for k, w in words.items() if c.get(k)]


class GateFailed(RuntimeError):
    """The vector gate found gaps: the change must not become visible (the caller's transaction rolls back)."""


def require(cur, mep_ids=None, tables=None, norm=True):
    """check(), raising GateFailed on any gap. -> the counts (stored with the run)."""
    counts = check(cur, mep_ids, tables, norm)
    bad = problems(counts)
    if bad:
        raise GateFailed("the vector gate stopped this change: " + "; ".join(bad))
    return counts


def is_test_database(cur):
    """Test vectors (the stub embedder) and loading without vectors are allowed only on a test database: one whose name says so
    (maia_test, the test suite's maia_ingest_test_*, the testers' maia_svc_test / maia_extract_test). The serving databases are
    named maia (local and Cloud SQL)."""
    name = cur.execute("SELECT current_database()").fetchone()[0]
    return name.startswith("maia_") and "test" in name


def main():
    """python -m maia_ingest.gate [--run ID | --mep-ids 1,2] [--tables …] [--no-norm]: the gate on a database (DATABASE_URL); exit 1
    on any gap. For the Cloud scripts after a load or a restore."""
    import psycopg
    ap = argparse.ArgumentParser(description="The vector gate: exit 1 on any missing or incompatible vector.")
    ap.add_argument("--run", type=int, help="the scope of this ingest run (ingest_runs.scope)")
    ap.add_argument("--mep-ids", help="comma-separated MEP ids (default: every MEP)")
    ap.add_argument("--tables", help="comma-separated searchable tables (default: all five)")
    ap.add_argument("--no-norm", action="store_true", help="skip the norm scan (minutes over every comment)")
    a = ap.parse_args()
    url = os.getenv("DATABASE_URL") or sys.exit("set DATABASE_URL")
    with psycopg.connect(url) as conn:
        cur = conn.cursor()
        ids, tables = None, None
        if a.run:
            row = cur.execute("SELECT scope FROM ingest_runs WHERE run_id = %s", (a.run,)).fetchone() or sys.exit(f"no run {a.run}")
            scope = row[0] if isinstance(row[0], dict) else json.loads(row[0] or "{}")
            ids, tables = scope.get("mep_ids"), scope.get("tables")
        if a.mep_ids:
            ids = [int(x) for x in a.mep_ids.split(",") if x.strip()]
        if a.tables:
            tables = [t.strip() for t in a.tables.split(",") if t.strip()]
        counts = check(cur, ids, tables, norm=not a.no_norm)
    for table, c in counts.items():
        print(f"{table:15} {c['records']:>11,} records · {c['missing']:,} missing · {c['wrong_dims']:,} wrong dims · {c['bad_norm']:,} bad norm")
    bad = problems(counts)
    if bad:
        print("GATE FAILED: " + "; ".join(bad))
        sys.exit(1)
    print("gate passed: no missing or incompatible vectors")


if __name__ == "__main__":
    main()
