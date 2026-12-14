"""Load EU_TPD_dashboard's outputs into maia-db.

  DATABASE_URL=postgresql://maia_ingest:...@host/maia  python -m maia_ingest --members 256810,256807 --embed stub
  ... --all --embed openai --yes-cost        everyone, real vectors (costs money: the estimate is printed first)
  ... --check                                read and check only; nothing is written
  ... --all --batch 50 --embed none          everyone, 50 MEPs per transaction, the texts without vectors (free; for checking)
Options: --members a,b (mep_ids) or --all (with --batch N: N MEPs per transaction, so memory stays small and a stop halfway keeps
the batches done); --embed openai (text-embedding-3-large, 1,024 dims; the serving databases), stub (test databases only:
maia_*test*) or none (no vectors: only into a test database or an empty one, a first load; its run stays vectors_pending until
`python -m maia_ingest.vectors apply` fills them and the gate passes; never with --delta);
--only t1,t2: load just these tables, nothing else touched (e.g. --all --only comment_repeats --embed none);
--run-by / --uploaded-by / --ica-key-owner for the run record (the ingestion service fills them).
"""
import argparse
import os
import sys
import time

from . import load
from .embed import embedder


def guard(a, url):
    """What may write without real vectors (4 Dec 2026: --embed none left 370k posts out of every search, and stub writes random
    vectors anywhere): stub only on a test database; none never with --delta (it writes searchable rows of a serving database),
    and in a replace load only on a test database or an empty one (a first load, then `vectors apply`)."""
    import psycopg
    from .gate import is_test_database
    with psycopg.connect(url) as conn:
        cur = conn.cursor()
        test = is_test_database(cur)
        name = cur.execute("SELECT current_database()").fetchone()[0]
        if a.embed == "stub" and not test:
            sys.exit(f"--embed stub writes test vectors: only on a test database (maia_*test*), not {name!r}")
        if a.embed in ("none", None) and a.delta:
            sys.exit("--delta writes searchable rows: --embed openai (or stub on a test database), never none")
        if a.embed in ("none", None) and not test:
            done = cur.execute("SELECT count(*) FROM ingest_runs WHERE status = 'done'").fetchone()[0]
            if done:
                sys.exit(f"--embed none on {name!r}, a database already in use ({done} finished runs): its rows would go into "
                         "searches without vectors. Use --embed openai, or load without vectors only into an empty database")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 2)[2])
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--members", help="comma-separated mep_ids")
    who.add_argument("--all", action="store_true")
    ap.add_argument("--embed", choices=["none", "stub", "openai"])
    ap.add_argument("--batch", type=int, default=0, help="with --all: MEPs per transaction")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", help="comma-separated tables: load just these")
    ap.add_argument("--yes-cost", action="store_true", help="with --embed openai: go on after the cost estimate")
    ap.add_argument("--delta", action="store_true",
                    help="write only what changed (new, changed, removed rows); unchanged rows keep their vectors; with --check: "
                         "compare with the database and print what would change, write nothing")
    ap.add_argument("--allow-deletes", action="store_true", help="with --delta: allow deleting more than 20%% of a table's rows in the scope")
    ap.add_argument("--run-by", default=os.getenv("USER", ""))
    ap.add_argument("--uploaded-by", default="")
    ap.add_argument("--ica-key-owner", default="")
    a = ap.parse_args()
    scope = None if a.all else {int(x) for x in a.members.split(",") if x.strip()}
    only = {t.strip() for t in a.only.split(",") if t.strip()} if a.only else None
    if only and only - set(load.TABLES):
        sys.exit(f"--only: no such table {sorted(only - set(load.TABLES))}; the tables: {', '.join(load.TABLES)}")
    if not a.check and a.embed in ("stub", "none", None):
        guard(a, os.getenv("DATABASE_URL") or sys.exit("set DATABASE_URL (the maia_ingest user's connection)"))
    if a.delta:
        url = os.getenv("DATABASE_URL") or sys.exit("set DATABASE_URL (the maia_ingest user's connection)")
        if not a.embed and not a.check:
            sys.exit("--embed openai (from the cache; only new texts are paid for) is required; stub only on a test database")
        emb = None if a.embed in (None, "none") else embedder(a.embed)
        info = {"run_by": a.run_by, "uploaded_by": a.uploaded_by, "ica_key_owner": a.ica_key_owner}
        batches = [scope] if not (a.all and a.batch) else None
        if batches is None:
            from .sources import members
            ids = sorted(int(x) for x in members(None)["mep_id"])
            batches = [set(ids[i:i + a.batch]) for i in range(0, len(ids), a.batch)]
        total, started = {}, time.time()
        for n, part in enumerate(batches, 1):
            try:
                run_id, counts, secs = load.run(url, part, emb, info, check_only=a.check, only=only, delta=True,
                                                allow_deletes=a.allow_deletes, yes_cost=a.yes_cost)
            except load.CheckFailed as e:
                sys.exit(f"stopped, nothing written in this batch: {e}")
            for t, c in counts.items():
                acc = total.setdefault(t, {})
                for k, v in c.items():
                    if isinstance(v, int):
                        acc[k] = acc.get(k, 0) + v
                    elif k == "stopped":
                        acc[k] = v
            if len(batches) > 1:
                print(f"batch {n}/{len(batches)}: {secs:.0f} s" + ("" if a.check else f", run {run_id}"), flush=True)
        print(f"{'table':18} {'inserted':>9} {'updated':>9} {'(text)':>8} {'deleted':>8} {'unchanged':>10} {'vectors':>8} {'new':>7}")
        for t, c in total.items():
            if "inserted" in c:
                print(f"{t:18} {c['inserted']:>9,} {c['updated']:>9,} {c['text_changed']:>8,} {c['deleted']:>8,} {c['unchanged']:>10,} "
                      f"{c['vectors_needed']:>8,} {c['vectors_new']:>7,}" + (f"   STOP: {c['stopped']}" if c.get("stopped") else ""))
            else:
                print(f"{t:18} " + ", ".join(f"{k} {v:,}" for k, v in c.items()))
        new = sum(c.get("vectors_new", 0) for c in total.values())
        print(("nothing written (--check)" if a.check else f"written in {(time.time() - started):.0f} s")
              + (f"; {new:,} texts not in the vector cache (paid on the OpenAI account, ~${new * 120 / 1e6 * 0.13:.2f})" if new else ""))
        return
    if a.check:
        _, counts, secs = load.run(None, scope, None, check_only=True, only=only)
        for t, n in counts.items():
            print(f"{t:18} {n:>10,}")
        print(f"checks passed ({secs:.0f} s); nothing written")
        return
    if not a.embed:
        sys.exit("--embed none (free, no vectors), stub (free, tests) or openai (costs money) is required")
    url = os.getenv("DATABASE_URL") or sys.exit("set DATABASE_URL (the maia_ingest user's connection)")
    if a.embed == "openai":
        frames = load.build(scope, only)
        chars = sum(frames[t][col].astype(str).str.len().sum() for t, (_, _, col) in load.TABLES.items() if col and t in frames and len(frames[t]))
        tokens = chars / 4
        print(f"embedding up to {tokens / 1e6:.1f}M tokens (fewer if cached) with text-embedding-3-large: "
              f"about ${tokens / 1e6 * 0.13:.2f} on the OpenAI account (the Batch API would halve it)")
        if not a.yes_cost:
            sys.exit("add --yes-cost to go on")
    emb = None if a.embed == "none" else embedder(a.embed)
    info = {"run_by": a.run_by, "uploaded_by": a.uploaded_by, "ica_key_owner": a.ica_key_owner}
    if a.all and a.batch:
        from .sources import members
        ids = sorted(int(x) for x in members(None)["mep_id"])
        total, started = {}, time.time()
        for i in range(0, len(ids), a.batch):
            part = set(ids[i:i + a.batch])
            run_id, counts, secs = load.run(url, part, emb, info, only=only)
            for t, n in counts.items():
                if isinstance(n, int):   # the vector gate's details are per batch, not summed
                    total[t] = total.get(t, 0) + n
            print(f"batch {i // a.batch + 1}/{-(-len(ids) // a.batch)}: {len(part)} MEPs, {counts.get('comments', 0):,} comments, "
                  f"run {run_id}, {secs:.0f} s", flush=True)
        gone = load.prune(url, set(ids)) if not only else 0
        for t, n in total.items():
            print(f"{t:18} {n:>10,}")
        print(f"all {len(ids)} MEPs loaded in {(time.time() - started) / 60:.0f} min" + (f"; {gone} no longer listed removed" if gone else ""))
        return
    run_id, counts, secs = load.run(url, scope, emb, info, only=only)
    for t, n in counts.items():   # a count, or a table's details (the vector gate, a delta's written/of): printed as they are
        print(f"{t:18} {n:>10,}" if isinstance(n, int) else f"{t:18} {n}")
    print(f"run {run_id} done in {secs:.0f} s")


if __name__ == "__main__":
    main()
