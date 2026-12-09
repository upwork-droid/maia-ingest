# maia-ingest

Part 2 of MAIA: loads EU_TPD_dashboard's finished outputs into maia-db. It never re-runs the comment analysis.

```
DATABASE_URL=postgresql://maia_ingest:...@host/maia ../.venv/bin/python -m maia_ingest --members 256810,257081 --embed stub
... --all --embed openai --yes-cost      # everyone with real vectors (prints the cost first; needs OPENAI_API_KEY)
... --all --batch 50 --embed none        # everyone, 50 MEPs per transaction, no vectors (free; to check the data in pgAdmin)
... --members ... --check                # read and check only; nothing written
```

| File | What |
| --- | --- |
| `maia_ingest/config.py` | where the inputs are (`MAIA_SOURCE`, default `~/Desktop/November 2026/EU_TPD_dashboard`), the platforms (rows), the embedding model, the columns that must never be loaded |
| `maia_ingest/sources.py` | one reader per table: a source file → that table's rows, for everyone or a set of mep_ids |
| `maia_ingest/platform_cards.py` | reads the platform cards the dashboard exports (`2_dashboard/output/chroma/platform_cards.jsonl`, by `export_platform_cards.py`, beside `member_cards.jsonl`): LinkedIn now, what they post about, who engages incl. named people, tobacco on LinkedIn, top posts |
| `maia_ingest/embed.py` | `text-embedding-3-large` at 1,024 dims through a local cache (`MAIA_VECTOR_CACHE`), or a stub for tests (free) |
| `maia_ingest/load.py` | checks first (no personal columns, every MEP known, unique keys), then every table for the scope replaced in one transaction; a record in `ingest_runs` |
| `tests/test_ingest.py` | on a fresh local database: matches the sources, no duplicates on a rerun, one MEP's reload leaves others alone, the checks stop bad input, search works |

Sources → tables: `hosting/data/meps.csv` (members, platform_stats, committees), the MEP list (+ `1_social_media/added/`:
member_accounts), `1_social_media/all_*_posts.csv` (posts), `hosting/data/weekly_activity.csv`, `hosting/data/evidence.csv`,
`3_tobacco_ties/` (votes, screened, earlier_term), `country_context/` (member_states, edge_cases), `5_member_analysis/clustering/`
(themes, member_summaries, comments with `usefulness_tags/` for kind and stance), `2_dashboard/output/` (cards, LinkedIn),
`LI_translated_comments/linkedin_posts_translated.csv` (platform_posts).

Tested on a 5-MEP sample (55,646 comments, every one with its tags) in ~2 min. **Before the full load (11.5M comments):**
a fast path is still to build: write the tables to files, load them with `COPY` with the vector index dropped and rebuilt
afterwards, and embed through OpenAI's Batch API (half price). The row-by-row path here is for one MEP at a time.
Not yet loaded: `comment_repeats` ("+n similar"), from the preprocessing's set-aside copies.

Own posts: `platform_posts` holds the MEPs' own posts with text, per platform as rows (`sources.OWN_POSTS`): LinkedIn from its
comment collection, and every platform with post deliveries (X, Facebook) from EU_TPD_dashboard's one list,
`1_social_media/own_post_platforms.py` (the merged deliveries of `own_posts.py`, run by `scripts/add_posts.py`). A new platform is
one entry there; maia-be's `country/eu.json` (`own_post_platforms`) says which platforms MAIA holds post texts for, and maia-be
checks at startup that maia-db holds the same ones (`/api/health` → `own_posts`). Posts that are only links, mentions or emoji are
left out (they count on the dashboard, but have nothing to search). After a delivery, `add_posts.py` prints the load for the MEPs
that changed as a delta: `--members … --only posts,platform_stats,weekly_activity,cards,platform_cards,platform_posts --delta
--embed openai` (`--check` first; texts already embedded come from the cache, free), then `maia-db/update_cloud.sh`. `--embed none` is
refused on a database in use (it made rows searchable without vectors); every write ends with the vector gate (`maia_ingest/gate.py`).
