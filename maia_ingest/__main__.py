"""Load EU_TPD_dashboard's outputs into maia-db.

  DATABASE_URL=postgresql://maia_ingest:...@host/maia  python -m maia_ingest --members 256810,256807 --embed stub
  ... --all --embed openai --yes-cost        everyone, real vectors (costs money: the estimate is printed first)
  ... --check                                read and check only; nothing is written
  ... --all --batch 50 --embed none          everyone, 50 MEPs per transaction, the texts without vectors (free; for checking)
Options: --members a,b (mep_ids) or --all (with --batch N: N MEPs per transaction, so memory stays small and a stop halfway keeps
the batches done); --embed none (no vectors: meaning-search off until they are added), stub (tests, free) or openai
(text-embedding-3-large, 1,024 dims);
--only t1,t2: load just these tables, nothing else touched (e.g. --all --only comment_repeats --embed none);
--run-by / --uploaded-by / --ica-key-owner for the run record (the ingestion service fills them).
"""
import argparse
import os
import sys
import time

from . import load
from .embed import embedder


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
    ap.add_argument("--run-by", default=os.getenv("USER", ""))
    ap.add_argument("--uploaded-by", default="")
    ap.add_argument("--ica-key-owner", default="")
    a = ap.parse_args()
    scope = None if a.all else {int(x) for x in a.members.split(",") if x.strip()}
    only = {t.strip() for t in a.only.split(",") if t.strip()} if a.only else None
    if only and only - set(load.TABLES):
        sys.exit(f"--only: no such table {sorted(only - set(load.TABLES))}; the tables: {', '.join(load.TABLES)}")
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
                total[t] = total.get(t, 0) + n
            print(f"batch {i // a.batch + 1}/{-(-len(ids) // a.batch)}: {len(part)} MEPs, {counts.get('comments', 0):,} comments, "
                  f"run {run_id}, {secs:.0f} s", flush=True)
        gone = load.prune(url, set(ids)) if not only else 0
        for t, n in total.items():
            print(f"{t:18} {n:>10,}")
        print(f"all {len(ids)} MEPs loaded in {(time.time() - started) / 60:.0f} min" + (f"; {gone} no longer listed removed" if gone else ""))
        return
    run_id, counts, secs = load.run(url, scope, emb, info, only=only)
    for t, n in counts.items():
        print(f"{t:18} {n:>10,}")
    print(f"run {run_id} done in {secs:.0f} s")


if __name__ == "__main__":
    main()
