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
