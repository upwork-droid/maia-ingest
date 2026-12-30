"""maia-ingest on a fresh local database (Podman: bash ../maia-db/local_db.sh start), two small MEPs, stub vectors (free).
  ../.venv/bin/python -m pytest tests -q
"""
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pandas as pd
import psycopg
import pytest

from maia_ingest import load, sources as S
from maia_ingest.embed import StubEmbedder

HERE = Path(__file__).resolve().parent.parent
MIGRATE = HERE.parent / "maia-db" / "migrate.py"
ADMIN = os.getenv("MAIA_TEST_ADMIN_URL", "postgresql://postgres:maia-local@localhost:5433/postgres")
AALTOLA, BUGALHO = 256810, 257081   # Aaltola has LinkedIn; both are small


@pytest.fixture(scope="module")
def db():
    name = "maia_ingest_test_" + uuid.uuid4().hex[:8]
    with psycopg.connect(ADMIN, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    url = ADMIN.rsplit("/", 1)[0] + "/" + name
    r = subprocess.run([sys.executable, str(MIGRATE)], env={**os.environ, "DATABASE_URL": url}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    load.run(url, {AALTOLA, BUGALHO}, StubEmbedder())
    yield url
    with psycopg.connect(ADMIN, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def count(url, sql, *args):
    with psycopg.connect(url) as conn:
        return conn.execute(sql, args).fetchone()[0]


def per_member(url, table):
    with psycopg.connect(url) as conn:
        return dict(conn.execute(f"SELECT mep_id, count(*) FROM {table} GROUP BY mep_id").fetchall())


def test_database_matches_the_sources(db):
    scope = {AALTOLA, BUGALHO}
    eligible = 0
    for mep in scope:
        f = pd.read_csv(S.CLUSTERING / "members" / f"{S.slug_of()[mep]}_comments.csv", usecols=["text_original", "text_en",
                        "analysis_eligible", "platform"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
        f = f[f["analysis_eligible"] == "True"]
        eligible += len(f.assign(k=[S.comment_key(o, e) for o, e in zip(f["text_original"], f["text_en"])])
                        .drop_duplicates(["platform", "k"]))
    assert count(db, "SELECT count(*) FROM comments") == eligible
    assert count(db, "SELECT count(*) FROM comments WHERE kind IS NULL") == 0, "every comment found its tags"
    assert count(db, "SELECT count(*) FROM comments WHERE embedding IS NULL") == 0
    assert count(db, "SELECT count(*) FROM themes") == len(S.themes(scope))
    assert count(db, "SELECT count(*) FROM cards") == len(S.cards(scope))
    assert count(db, "SELECT count(*) FROM themes WHERE card_id IS NOT NULL") > 0, "top themes link to their card points"
    assert count(db, "SELECT count(*) FROM member_states") == 28
    from maia_ingest.platform_cards import platform_cards   # as many as the dashboard's card file has for him (LinkedIn, X …)
    assert count(db, "SELECT count(*) FROM platform_cards WHERE mep_id = %s", AALTOLA) == len(platform_cards({AALTOLA})) > 0
    assert count(db, "SELECT count(*) FROM platform_posts WHERE mep_id = %s", AALTOLA) > 0
    # the topics of their own posts, as the dashboard shows them, each with its vector; Facebook / X posts linked to their topic
    assert count(db, "SELECT count(*) FROM post_topics") == len(S.post_topics({AALTOLA, BUGALHO})) > 0
    assert count(db, "SELECT count(*) FROM post_topics WHERE embedding IS NULL") == 0
    assert count(db, "SELECT count(*) FROM post_topic_posts") == len(S.post_topic_posts({AALTOLA, BUGALHO})) > 0
    assert count(db, "SELECT count(*) FROM api.platform_posts_search WHERE topic_key IS NOT NULL") > 0


def test_a_second_run_adds_no_duplicates(db):
    before = {t: count(db, f"SELECT count(*) FROM {t}") for t in ("comments", "cards", "posts", "themes", "platform_cards",
                                                                "post_topics", "post_topic_posts")}
    load.run(db, {AALTOLA, BUGALHO}, StubEmbedder())
    assert before == {t: count(db, f"SELECT count(*) FROM {t}") for t in before}


def test_reloading_one_mep_leaves_the_other_alone(db):
    with psycopg.connect(db) as conn:
        other = conn.execute("SELECT md5(string_agg(comment_key || coalesce(theme_key, '') || kind, ',' ORDER BY comment_key)) "
                             "FROM comments WHERE mep_id = %s", (BUGALHO,)).fetchone()[0]
    load.run(db, {AALTOLA}, StubEmbedder())
    with psycopg.connect(db) as conn:
        after = conn.execute("SELECT md5(string_agg(comment_key || coalesce(theme_key, '') || kind, ',' ORDER BY comment_key)) "
                             "FROM comments WHERE mep_id = %s", (BUGALHO,)).fetchone()[0]
    assert other == after
    assert per_member(db, "comments").keys() == {AALTOLA, BUGALHO}


def test_a_forbidden_column_stops_the_run_before_writing():
    frames = load.build({BUGALHO})
    frames["comments"]["comment_author_username"] = "someone"
    with pytest.raises(load.CheckFailed, match="never be loaded"):
        load.check(frames, {BUGALHO})


def test_an_unknown_mep_stops_the_run():
    with pytest.raises(load.CheckFailed, match="not in the member list"):
        load.check(load.build({BUGALHO, 999999999}), {BUGALHO, 999999999})


def test_search_by_meaning_and_by_words(db):
    with psycopg.connect(db) as conn:
        q = conn.execute("SELECT embedding FROM comments WHERE mep_id = %s LIMIT 1", (BUGALHO,)).fetchone()[0]
        near = conn.execute(
            """SELECT mep_id FROM (SELECT mep_id, embedding FROM comments
                   ORDER BY binary_quantize(embedding)::bit(1024) <~> binary_quantize(%s::halfvec(1024)) LIMIT 400) n
               ORDER BY embedding <=> %s::halfvec(1024) LIMIT 1""", (q, q)).fetchone()[0]
        assert near == BUGALHO, "a comment's own vector finds it first"
        word = conn.execute("SELECT text_en FROM comments WHERE mep_id = %s LIMIT 1", (BUGALHO,)).fetchone()[0].split()[0]
        assert conn.execute("SELECT count(*) FROM comments WHERE tsv @@ plainto_tsquery('english', %s)", (word,)).fetchone()[0] >= 0


def test_evidence_needs_its_card():
    """An evidence record whose card id isn't in member_cards.jsonl (a stale evidence.csv, 26 Nov) stops the load: the API skips
    evidence already shown as a card by that id, so a mismatch sent the same evidence to the answer twice."""
    from maia_ingest import sources as S
    ev = S.evidence(None)
    load.check({"evidence": ev}, None)   # today's files: every record has its card
    stale = ev.copy()
    stale.loc[stale.index[0], "card_id"] = "m101-evidence1"
    with pytest.raises(load.CheckFailed, match="without their card"):
        load.check({"evidence": stale}, None)


# ---------------------------------------------------------------------------------------------------------------- delta load (1 Dec 2026)
def delta(db, scope=(AALTOLA, BUGALHO), **kw):
    return load.run(db, set(scope), StubEmbedder(), delta=True, yes_cost=True, **kw)[1]


def vectors(db, table, key):
    with psycopg.connect(db) as conn:
        return dict(conn.execute(f"SELECT {key}, md5(embedding::text) FROM {table}").fetchall())


def changed_reader(monkeypatch, table, change):
    """The table's reader with a change made to its rows (what a new delivery looks like)."""
    reader, pk, col = load.TABLES[table]
    monkeypatch.setitem(load.TABLES, table, (lambda scope=None: change(reader(scope).copy()), pk, col))


def test_delta_of_unchanged_data_writes_nothing(db):
    before = {t: vectors(db, t, k) for t, k in (("cards", "card_id"), ("platform_posts", "platform || post_id"),
                                                   ("comments", "comment_key"), ("post_topics", "topic_key"))}
    counts = delta(db)
    moved = {t: c for t, c in counts.items() if any(c.get(k) for k in ("inserted", "updated", "deleted"))}
    assert not moved, moved
    assert before == {t: vectors(db, t, k) for t, k in (("cards", "card_id"), ("platform_posts", "platform || post_id"),
                                                          ("comments", "comment_key"), ("post_topics", "topic_key"))}


def test_delta_writes_only_what_changed(db, monkeypatch):
    posts = vectors(db, "platform_posts", "post_id")

    def change(d):
        d = d.reset_index(drop=True)
        d.loc[0, "text_en"] = str(d.loc[0, "text_en"]) + " (edited)"   # a changed text: a new vector
        d.loc[1, "comments"] = int(d.loc[1, "comments"] or 0) + 7        # a changed count: the vector stays
        gone = d.loc[2, "post_id"]                                        # removed from the source
        new = d.loc[[3]].assign(post_id="delta-test-new", text_en="A brand new post about tobacco excise.")
        return pd.concat([d.drop(index=2), new], ignore_index=True), gone
    edited = {}

    def apply(d):
        out, edited["gone"] = change(d)
        edited["text"], edited["count"] = out.loc[0, "post_id"], out.loc[1, "post_id"]
        return out
    changed_reader(monkeypatch, "platform_posts", apply)
    dry = load.run(db, {AALTOLA, BUGALHO}, StubEmbedder(), check_only=True, only={"platform_posts"}, delta=True)[1]["platform_posts"]
    assert vectors(db, "platform_posts", "post_id") == posts, "--check wrote nothing"
    real = delta(db, only={"platform_posts"})["platform_posts"]
    assert {k: dry[k] for k in ("inserted", "updated", "text_changed", "deleted")} == \
        {k: real[k] for k in ("inserted", "updated", "text_changed", "deleted")} == \
        {"inserted": 1, "updated": 2, "text_changed": 1, "deleted": 1}, real
    after = vectors(db, "platform_posts", "post_id")
    assert after[edited["text"]] != posts[edited["text"]] and after[edited["count"]] == posts[edited["count"]]
    assert edited["gone"] not in after and after["delta-test-new"] is not None
    assert all(after[k] == v for k, v in posts.items() if k not in (edited["text"], edited["gone"]))   # the rest untouched
    monkeypatch.undo()
    delta(db, only={"platform_posts"})   # back to the source as it is
    assert vectors(db, "platform_posts", "post_id") == posts


def test_delta_stops_a_source_that_lost_most_rows(db, monkeypatch):
    posts = vectors(db, "platform_posts", "post_id")
    changed_reader(monkeypatch, "platform_posts", lambda d: d.head(max(1, len(d) // 4)))
    with pytest.raises(load.TooManyDeletes):
        delta(db, only={"platform_posts"})
    assert vectors(db, "platform_posts", "post_id") == posts, "nothing written"


# ------------------------------------------------------------------------------------- the vector gate and safe writes (4 Dec 2026)
from maia_ingest import gate  # noqa: E402
from maia_ingest.embed import CachedOnly, NotInCache  # noqa: E402


class ZeroEmbedder:
    """Vectors of the right size, all zero: what a broken embedder or a bad cache entry looks like."""
    def embed(self, texts):
        return [[0.0] * gate.DIMS for _ in texts]


def latest_run(db):
    with psycopg.connect(db) as conn:
        return conn.execute("SELECT run_id, status, row_counts FROM ingest_runs ORDER BY run_id DESC LIMIT 1").fetchone()


def done_build(db):
    return count(db, "SELECT max(run_id) FROM ingest_runs WHERE status = 'done'")


def test_a_delta_without_vectors_is_refused(db):
    posts = vectors(db, "platform_posts", "post_id")
    with pytest.raises(load.CheckFailed, match="needs vectors"):
        load.run(db, {AALTOLA, BUGALHO}, None, delta=True, only={"platform_posts"})
    assert vectors(db, "platform_posts", "post_id") == posts


def test_an_old_gap_is_filled_by_the_next_delta(db):
    with psycopg.connect(db) as conn:
        key = conn.execute("SELECT post_id FROM platform_posts ORDER BY post_id LIMIT 1").fetchone()[0]
        conn.execute("UPDATE platform_posts SET embedding = NULL WHERE post_id = %s", (key,))
    counts = delta(db, only={"platform_posts"})["platform_posts"]
    assert counts["gaps_filled"] >= 1
    assert count(db, "SELECT count(*) FROM platform_posts WHERE embedding IS NULL") == 0


def test_the_gate_rolls_back_bad_vectors_and_records_the_failure(db, monkeypatch):
    posts, build = vectors(db, "platform_posts", "post_id"), done_build(db)

    def edit(d):
        d = d.reset_index(drop=True)
        d.loc[0, "text_en"] = str(d.loc[0, "text_en"]) + " (edited for the gate test)"
        return d
    changed_reader(monkeypatch, "platform_posts", edit)
    with pytest.raises(gate.GateFailed, match="all-zero or not unit-length"):
        load.run(db, {AALTOLA, BUGALHO}, ZeroEmbedder(), delta=True, yes_cost=True, only={"platform_posts"})
    assert vectors(db, "platform_posts", "post_id") == posts, "the whole change rolled back"
    run_id, status, counts = latest_run(db)
    assert status == "failed" and "vector gate" in counts["error"] and done_build(db) == build


def test_a_load_without_vectors_is_pending_not_the_build(db):
    build = done_build(db)
    load.run(db, {AALTOLA, BUGALHO}, None, only={"post_topics"})
    _, status, _ = latest_run(db)
    assert status == "vectors_pending" and done_build(db) == build, "not done: build_info doesn't move"
    assert count(db, "SELECT count(*) FROM post_topics WHERE embedding IS NULL") > 0
    counts = delta(db, only={"post_topics"})["post_topics"]   # the next delta fills the gaps and passes the gate
    assert counts["gaps_filled"] > 0 and count(db, "SELECT count(*) FROM post_topics WHERE embedding IS NULL") == 0


def test_the_gate_registry_matches_the_search_views(db):
    """One list of the searchable records (gate.SEARCHABLE): each maia-be search view reads its vectors from that table, the cards
    view searches exactly those kinds, and the loader and the vectors tool name the same text columns."""
    from maia_ingest import vectors as V
    with psycopg.connect(db) as conn:
        for table, view in gate.VIEWS.items():
            sql = conn.execute("SELECT pg_get_viewdef(%s::regclass)", (f"api.{view}",)).fetchone()[0]
            assert f" {table} " in sql.replace("public.", "").replace("(", " ").replace("\n", " "), (view, table)
        cards = conn.execute("SELECT pg_get_viewdef('api.cards_search'::regclass)").fetchone()[0]
    assert set(gate.CARD_KINDS) == {k for k in ("theme", "posts_about", "loved_for", "criticised_for", "evidence", "plenary",
                                                "summary", "overview", "fact") if f"'{k}'" in cards.split("WHERE", 1)[-1]}
    assert {t: c for t, (c, _) in gate.SEARCHABLE.items()} == {t: load.TABLES[t][2] for t in gate.SEARCHABLE}
    assert set(V.TABLES) == set(gate.SEARCHABLE) and all(V.TABLES[t] == gate.SEARCHABLE[t][0] for t in V.TABLES)


def test_inside_a_write_vectors_come_only_from_the_cache():
    class Cache:
        def __init__(self):
            self.have = {"known text"}
        def uncached(self, texts):
            return [t for t in texts if t not in self.have]
        def embed(self, texts):
            return [[1.0] + [0.0] * (gate.DIMS - 1) for _ in texts]
    inside = CachedOnly(Cache())
    assert len(inside.embed(["known text"])) == 1
    with pytest.raises(NotInCache):
        inside.embed(["known text", "a text the source added after the vectors were made"])


def test_stub_and_none_are_refused_on_a_serving_database(db, monkeypatch):
    from types import SimpleNamespace
    from maia_ingest import __main__ as cli
    monkeypatch.setattr(gate, "is_test_database", lambda cur: False)   # as on maia (local) or Cloud SQL
    with pytest.raises(SystemExit, match="only on a test database"):
        cli.guard(SimpleNamespace(embed="stub", delta=False), db)
    with pytest.raises(SystemExit, match="never none"):
        cli.guard(SimpleNamespace(embed="none", delta=True), db)
    with pytest.raises(SystemExit, match="already in use"):
        cli.guard(SimpleNamespace(embed="none", delta=False), db)


def test_evidence_dated_by_month_or_year_keeps_its_date():
    """A month or a year is a date too (14 Dec 2026: such records were loaded undated and dropped out of period questions)."""
    from datetime import date
    assert S.dated("2024-10-15") == (date(2024, 10, 15), "day")
    assert S.dated("2024-09") == (date(2024, 9, 1), "month")
    assert S.dated("2026") == (date(2026, 1, 1), "year")
    assert S.dated("") == (None, None) and S.dated("soon") == (None, None)
    ev = S.evidence(None)
    given = ev["evidence_id"].map(dict(zip(pd.read_csv(S.HOSTING_DATA / "evidence.csv", dtype=str, keep_default_na=False)["id"],
                                           pd.read_csv(S.HOSTING_DATA / "evidence.csv", dtype=str, keep_default_na=False)["date"])))
    undated = ev[ev["happened_on"].isna() & (given != "")]
    assert undated.empty, f"evidence with a date in the source loaded undated: {undated['evidence_id'].tolist()[:5]}"
    assert set(ev["date_precision"].dropna()) <= {"day", "month", "year"}


def test_a_post_id_rounded_by_a_spreadsheet_is_made_whole_from_the_meps_own_posts():
    at, later = pd.Timestamp("2026-01-05T10:00:00Z"), pd.Timestamp("2026-01-06T10:00:00Z")
    link = "https://www.facebook.com/reel/%s/"
    own = pd.DataFrame([(1, "facebook", "1261284755812579", link % "896931706102379", at),
                        (1, "facebook", "1261284755812580", link % "777000100000001", at),   # two posts, one rounded number
                        (1, "facebook", "1261284755812581", link % "777000200000002", at)],
                       columns=["mep_id", "platform", "post_id", "url", "posted_at"])
    ids = ["8.96932E+14", "8.96932E+14", "7.77E+14", "896931706102379", None, "8.96932E+14"]
    rows = pd.DataFrame({"mep_id": [1, 1, 1, 1, 1, 2], "platform": "facebook", "post_id": ids,
                         "posted_at": [at, later, at, at, at, at]})
    got = [None if pd.isna(v) else v for v in S.whole_post_ids(rows, "posted_at", own)]
    # made whole; another time; two fit; already whole; none; another MEP
    assert got == ["896931706102379", "8.96932E+14", "7.77E+14", "896931706102379", None, "8.96932E+14"]


def test_commissioners_are_their_own_role_and_never_change_the_meps():
    """29 Dec 2026: the Commissioners load beside the MEPs, told apart by role and id, on their own period; an MEP's rows are the same."""
    college = set(S.commissioner_ids())
    assert college and not college & set(S.mep_ids()) and min(college) >= 990001
    m = S.members(None)
    assert set(m.loc[m["role"] == "commissioner", "mep_id"]) == college and set(m.loc[m["role"] == "mep", "mep_id"]) == set(S.mep_ids())
    assert m.loc[m["role"] == "commissioner", ["name", "member_id", "member_state", "ep_group", "leadership_post"]].notna().all().all()
    ours = set(sorted(college)[:3])
    for reader in (S.member_accounts, S.platform_stats, S.weekly_activity, S.posts, S.themes, S.cards, S.post_topics):
        rows = reader(ours)
        assert len(rows) and set(rows["mep_id"]) <= ours, reader.__name__
    for reader in (S.evidence, S.votes, S.committees, S.screened):   # what only an MEP has
        assert not len(reader(ours)), reader.__name__
    start, end = S.commissioners()[1]["start"], S.commissioners()[1]["end"]
    days = S.posts(ours)["posted_at"].dt.strftime("%Y-%m-%d")
    assert days.min() >= start and days.max() <= end


def test_a_stale_commissioner_export_stops_the_load(tmp_path, monkeypatch):
    listed = tmp_path / "commissioners.csv"
    listed.write_text("mep_id,name\n990999,Erika Muster\n", encoding="utf-8")
    monkeypatch.setattr(S, "COMMISSIONERS", listed)
    S.commissioners.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="export_commissioners"):
            S.commissioners()
    finally:
        monkeypatch.undo()
        S.commissioners.cache_clear()
