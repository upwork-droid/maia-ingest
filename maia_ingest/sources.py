"""Readers: one per table, from EU_TPD_dashboard's finished outputs to that table's rows (a DataFrame with exactly the
table's columns), for all MEPs (scope None) or a set of mep_ids. Everything links on mep_id.

The MEPs and, since 29 Dec 2026, the Commissioners (ids 990001 on), in every reader (_scope): the people of meps.csv and of
commissioners.csv (the members table, which says each one's role), and none else, with --all and with --members alike. MAIA never
mixes the two: maia-db's views show one role at a time (027). The Commissioners' facts are the dashboard's own export
(2_dashboard/export_commissioners.py), and their posts have their own period."""
import ast
import glob
import hashlib
import json
import re
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import (CLUSTERING, COMMISSIONERS, COUNTRY, DASHBOARD_OUT, HOSTING_DATA, PLATFORMS, POST_FILES, PREPROCESSED, READ, SOCIAL,
                     SOURCE, TAGS, TOBACCO, country_codes)


def _scope(scope):
    """The ids a reader keeps: the MEPs and the Commissioners, or those of them in scope."""
    known = mep_ids() | commissioner_ids()
    return known if scope is None else known & {int(m) for m in scope}


def _in(scope, ids):
    return ids.isin(_scope(scope))


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def handle(url):
    """One key per account, however the link was written (as 1_social_media/added_data.account_key)."""
    v = str(url or "").strip().lower().rstrip("/")
    if "profile.php" in v:
        return re.sub(r"^(https?://)?(www\.|m\.|web\.)?", "", v)
    v = re.sub(r"^(https?://)?(www\.|m\.|web\.|mobile\.)?", "", v.split("?")[0]).rstrip("/")
    m = re.match(r"(?:[a-z]{2}\.)?linkedin\.com/(?:in|company)/([^/]+)", v)   # a page inside a LinkedIn profile -> the profile
    if m:
        return m.group(1)
    return v.rsplit("/", 1)[-1]


@lru_cache(maxsize=1)
def meps_csv():
    d = pd.read_csv(HOSTING_DATA / "meps.csv", **READ)
    d["mep"] = d["mep_id"].map(_int)
    return d


@lru_cache(maxsize=1)
def mep_ids():
    """Every MEP's mep_id (meps.csv: the members table's rows)."""
    return frozenset(int(m) for m in meps_csv()["mep"].dropna())


@lru_cache(maxsize=1)
def commissioners():
    """The Commissioners' records and their period, as the dashboard exports them: ({id: record}, period). The list
    (commissioners.csv) and the export must name the same people: a stale export stops the load."""
    if not COMMISSIONERS.exists():
        return {}, {}
    listed = {int(i) for i in pd.read_csv(COMMISSIONERS, **READ)["mep_id"]}
    path = DASHBOARD_OUT / "chroma" / "commissioners.json"
    d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"people": [], "period": {}}
    out = {int(p["mep"]): p for p in d["people"]}
    if set(out) != listed:
        raise RuntimeError(f"{path.name} does not hold the Commissioners of {COMMISSIONERS.name} (off by {sorted(set(out) ^ listed)[:5]}): "
                           "run 2_dashboard/export_commissioners.py, then load again")
    return out, d["period"]


def commissioner_ids():
    return frozenset(commissioners()[0])


@lru_cache(maxsize=1)
def slug_of():
    """mep_id -> the comment analysis' member_id (e.g. dainius-zalimas-256807)."""
    ids = pd.read_csv(PREPROCESSED / "member_index_normalised_processed.csv", usecols=["member_id"], **READ)["member_id"]
    return {int(m.rsplit("-", 1)[1]): m for m in ids}


@lru_cache(maxsize=1)
def position_of():
    """the dashboard's list position (m000) -> mep_id"""
    d = meps_csv()
    return dict(zip(d["member_id"], d["mep"]))


@lru_cache(maxsize=1)
def card_records():
    out = []
    for name in ("member_cards.jsonl", "commissioner_cards.jsonl"):
        path = DASHBOARD_OUT / "chroma" / name
        for line in path.open(encoding="utf-8") if path.exists() or name == "member_cards.jsonl" else []:
            r = json.loads(line)
            meta = r["metadata"] if isinstance(r["metadata"], dict) else ast.literal_eval(r["metadata"])
            out.append((r["id"], r["document"], meta))
    return out


@lru_cache(maxsize=1)
def people():
    p = json.load(open(DASHBOARD_OUT / "people.json", encoding="utf-8"))
    items = p.get("people", []) if isinstance(p, dict) else p
    return [x for x in items if isinstance(x, dict) and _int(x.get("mep"))] + list(commissioners()[0].values())


# ---------------------------------------------------------------------------------------------------------------------------
def member_states(scope=None):
    facts = json.load(open(COUNTRY / "member_states.json", encoding="utf-8"))
    local = json.load(open(COUNTRY / "local_facts.json", encoding="utf-8"))
    rows = []
    for code, doc in facts.items():
        name = "European Union" if code == "EU" else local.get(code, {}).get("country", doc.get("country", code))
        rows.append({"code": code, "name": name, "researched_on": doc.get("researched_on"),
                     "facts": json.dumps({"researched": doc, "project": local.get(code, {})}, ensure_ascii=False)})
    return pd.DataFrame(rows)


NOT_SEARCHED = "Not searched, nothing on file"   # the dashboard's category for someone whose tobacco ties were never searched


def members(scope=None):
    d = meps_csv()
    d = d[_in(scope, d["mep"])]
    codes = country_codes()
    slugs = slug_of()
    meps = pd.DataFrame({
        "mep_id": d["mep"], "role": "mep", "member_id": d["mep"].map(slugs), "name": d["name"],
        "member_state": d["member_state"].map(codes), "national_party": d["national_party"], "ep_group": d["political_group"],
        "leadership_post": d["leadership_post"].replace("", None), "leadership_level": d["leadership_level"].replace("", None),
        "age": d["age"].map(_int), "gender": d["gender"].replace("", None),
        "bio_summary": d["summary"].where(d["summary"] != "", d["background"]).replace("", None),
        "tobacco_category": d["tobacco_category"].replace("", None), "photo_url": None})
    # a Commissioner: ep_group holds their European party (EPP, S&D …: they sit in no EP group), leadership_post what they are in
    # the Commission ("Commissioner, Health and Animal Welfare")
    rows = [{"mep_id": i, "role": "commissioner", "member_id": slugs.get(i), "name": p["n"], "member_state": codes.get(p["ms"]),
             "national_party": p.get("np") or None, "ep_group": p.get("ep") or None,
             "leadership_post": p["pf"] if p.get("role") == "President" else "; ".join(p["br"]["posts"]),
             "leadership_level": p["br"]["level"], "age": _int(p.get("age")), "gender": (p.get("gender") or "").capitalize() or None,
             "bio_summary": " ".join(x for x in (p["br"].get("career"), f"Education: {p['br']['edu']}." if p["br"].get("edu") else "",
                                                 f"Earlier posts: {'; '.join(p['br']['past'])}." if p["br"].get("past") else "",
                                                 f"Responsible for: {p['tob']}." if p.get("tob") else "") if x) or None,
             "tobacco_category": NOT_SEARCHED, "photo_url": None}
            for i, p in commissioners()[0].items() if i in _scope(scope)]
    if not rows:
        return meps
    return pd.concat([meps, pd.DataFrame(rows, columns=meps.columns)], ignore_index=True) if len(meps) else pd.DataFrame(rows, columns=meps.columns)


def member_accounts(scope=None):
    sheet = pd.read_csv(SOCIAL / "All_MEPs" / "EU_Parliament_all_MEPs_enriched.csv", **READ)
    sheet["mep"] = sheet["mep_id"].map(_int)
    if COMMISSIONERS.exists():
        college = pd.read_csv(COMMISSIONERS, **READ)
        sheet = pd.concat([sheet, college.assign(mep=college["mep_id"].map(_int))], ignore_index=True).fillna("")
    sheet = sheet[_in(scope, sheet["mep"])]
    added_file = SOCIAL / "added" / "accounts.csv"
    added = set()
    if added_file.exists():
        a = pd.read_csv(added_file, **READ)
        added = {(p, handle(u)) for p, u in zip(a["platform"], a["url"])}
    rows = []
    for _, r in sheet.iterrows():
        for p in PLATFORMS:
            for rank, col in ((1, f"{p}_url"), (2, f"{p}_url_2")):
                url = r.get(col, "")
                if url:
                    rows.append({"mep_id": r["mep"], "platform": p, "url": url, "rank": rank, "added": (p, handle(url)) in added})
    return pd.DataFrame(rows, columns=["mep_id", "platform", "url", "rank", "added"]).drop_duplicates(["mep_id", "platform", "url"])


# a dashboard record's keys, in the build's platform order (2_dashboard/build_map.py PLAT): platform, its counts, its weeks
DASHBOARD_KEYS = (("facebook", "fb", "f"), ("instagram", "ig", "i"), ("youtube", "yt", "y"), ("x", "x", "x"), ("linkedin", "li", "l"),
                  ("tiktok", "tt", "t"))


def platform_stats(scope=None):
    d = meps_csv()
    d = d[_in(scope, d["mep"])]
    rows = []
    for _, r in d.iterrows():
        for p in PLATFORMS:
            for period, suffix, followers in (("all", "", r.get(f"{p}_followers")), ("first_3_months", "_period_1", None),
                                             ("last_3_months", "_period_2", None)):
                rows.append({"mep_id": r["mep"], "platform": p, "period": period, "followers": _int(followers),
                             "posts": _int(r.get(f"{p}_posts{suffix}")), "reactions": _int(r.get(f"{p}_reactions{suffix}"))})
    for i, c in commissioners()[0].items():
        if i in _scope(scope):
            for n, (p, short, _) in enumerate(DASHBOARD_KEYS):   # pw / rw: [first, last three months], one number per platform
                for period, posts_, reactions in (("all", c[f"{short}p"], c[f"{short}r"]), ("first_3_months", c["pw"][0][n], c["rw"][0][n]),
                                                  ("last_3_months", c["pw"][1][n], c["rw"][1][n])):
                    rows.append({"mep_id": i, "platform": p, "period": period, "followers": None, "posts": _int(posts_),
                                 "reactions": _int(reactions)})
    return pd.DataFrame(rows)


def committees(scope=None):
    d = meps_csv()
    d = d[_in(scope, d["mep"])]
    rows = []
    for mep, text in zip(d["mep"], d["committees"]):
        for part in [x.strip() for x in text.split(";") if x.strip()]:
            m = re.match(r"^(.*?)\s*\((.*)\)$", part)
            code = (m.group(1) if m else part).strip()
            rows.append({"mep_id": mep, "committee": code, "role": (m.group(2).strip().lower() if m else None),
                         "name": committee_names().get(code)})
    return pd.DataFrame(rows, columns=["mep_id", "committee", "role", "name"]).drop_duplicates(["mep_id", "committee"])


@lru_cache(maxsize=1)
def committee_names():
    """Committee code -> English name ("AFET" -> "Foreign Affairs"), as the dashboard shows them (people.json 'cm')."""
    return {c["ab"]: c["en"] for p in people() for c in p.get("cm") or [] if c.get("ab") and c.get("en")}


def posts(scope=None, accounts=None):
    accounts = member_accounts(None) if accounts is None else accounts
    owner = {(p, handle(u)): m for p, u, m in zip(accounts["platform"], accounts["url"], accounts["mep_id"])}
    frames = []
    for p, name in POST_FILES.items():
        path = SOCIAL / name
        if not path.exists():
            continue
        d = pd.read_csv(path, usecols=lambda c: c in ("mep_id", "source_url", "post_id", "post_created_at_utc", "post_url",
                                                      "reactions_total", "comments_total"), **READ)
        own = d["mep_id"].map(_int) if "mep_id" in d else pd.Series(None, index=d.index)
        by_account = [owner.get((p, handle(u))) for u in d["source_url"]]
        mep = own.where(own.notna(), pd.Series(by_account, index=d.index))
        frames.append(pd.DataFrame({"mep_id": mep, "platform": p, "post_id": d["post_id"], "account": d["source_url"],
                                    "posted_at": pd.to_datetime(d["post_created_at_utc"], utc=True, errors="coerce"),
                                    "url": d["post_url"], "reactions": d["reactions_total"].map(_int),
                                    "comments": d["comments_total"].map(_int) if "comments_total" in d else None}))
    out = pd.concat(frames, ignore_index=True)
    out = out[out["mep_id"].notna() & (out["post_id"] != "") & _in_dashboard_period(out["posted_at"], out["mep_id"])]
    out["mep_id"] = out["mep_id"].astype(int)
    out = out[_in(scope, out["mep_id"])]
    return out.drop_duplicates(["platform", "post_id"])


def weekly_activity(scope=None):
    d = pd.read_csv(HOSTING_DATA / "weekly_activity.csv", **READ)
    d["mep"] = d["member_id"].map(position_of())
    d = d[d["mep"].notna() & _in(scope, d["mep"])]
    meps = pd.DataFrame({"mep_id": d["mep"].astype(int), "platform": d["platform"].str.lower(), "week_start": d["week_start"],
                         "posts": d["posts"].map(_int).fillna(0).astype(int),
                         "reactions": d["reactions"].map(_int).fillna(0).astype(int)})
    people_, period = commissioners()   # their own weeks, from their period's first day
    rows = [{"mep_id": i, "platform": p, "week_start": (date.fromisoformat(period["start"]) + timedelta(days=7 * n)).isoformat(),
             "posts": int(a or 0), "reactions": int(b or 0)}
            for i, c in people_.items() if i in _scope(scope) for p, _, w in DASHBOARD_KEYS
            for n, (a, b) in enumerate(zip(c[f"w{w}p"], c[f"w{w}r"])) if a or b]
    return pd.concat([meps, pd.DataFrame(rows, columns=meps.columns)], ignore_index=True) if rows else meps


DATE_FORMS = (("%Y-%m-%d", 10, "day"), ("%Y-%m", 7, "month"), ("%Y", 4, "year"))


def dated(value):
    """A record's date as the source gives it ('2024-10-15', '2024-09', '2026') -> (the first day it covers, 'day' | 'month' |
    'year'); unreadable -> (None, None). A month or a year was loaded undated until 14 Dec 2026 (45 of the EU's 430 evidence
    records, 11 of the UK's 259): stored as its first day, the API prints it at its precision (db migration evidence_date_precision)."""
    v = str(value or "").strip()
    for fmt, length, precision in DATE_FORMS:
        if len(v) >= length:
            try:
                return datetime.strptime(v[:length], fmt).date(), precision
            except ValueError:
                pass
    return None, None


def evidence(scope=None):
    d = pd.read_csv(HOSTING_DATA / "evidence.csv", **READ)
    d["mep"] = d["mep_id"].map(_int)
    d = d[_in(scope, d["mep"])]
    when = [dated(v) for v in d["date"]]
    return pd.DataFrame({"evidence_id": d["id"], "mep_id": d["mep"], "kind": d["category"].replace("", "evidence"),
                         "side": d["side"].str.replace("-aligned", "", regex=False).str.replace("tobacco-", "", regex=False),
                         "strength": d["strength"], "evidence_type": d["evidence_type"],
                         "happened_on": [w[0] for w in when], "date_precision": [w[1] for w in when], "document": d["document"],
                         "source_url": d["source_url"], "seat_category": d["seat_category"], "card_id": d["id"]})


def votes(scope=None):
    v = pd.read_csv(TOBACCO / "4_votes" / "member_votes_12_countries.csv", **READ)
    t = pd.read_csv(TOBACCO / "4_votes" / "tobacco_votes_10th_term.csv", **READ).set_index("id")
    v["mep"] = v["member_id"].map(_int)
    v = v[_in(scope, v["mep"]) & v["mep"].isin(set(meps_csv()["mep"]))]
    title = t["procedure_title"].where(t["procedure_title"] != "", t["display_title"])
    return pd.DataFrame({"vote_id": v["vote_id"], "mep_id": v["mep"],
                         "file": v["vote_id"].map(title) + " — " + v["vote_id"].map(t["description"]),
                         "voted_on": pd.to_datetime(v["vote_id"].map(t["timestamp"]), errors="coerce").dt.date,
                         "position": v["position"].str.lower().str.replace("_", " ")})


def screened(scope=None):
    d = pd.read_csv(TOBACCO / "screen_meps.csv", **READ)
    d["mep"] = d["mep id"].map(_int)
    d = d[_in(scope, d["mep"])]
    return pd.DataFrame({"mep_id": d["mep"], "tier": d["tier"], "score": pd.to_numeric(d["score"], errors="coerce"),
                         "note": d["reviewer note"].replace("", None)}).drop_duplicates("mep_id")


def earlier_term(scope=None):
    d = pd.read_csv(TOBACCO / "record_extra.csv", **READ)
    d["mep"] = d["mep id"].map(_int)
    d = d[_in(scope, d["mep"]) & d["mep"].isin(set(meps_csv()["mep"]))].copy()
    d["n"] = d.groupby("mep").cumcount() + 1
    record = (d["date"] + ": " + d["signal"] + ", " + d["organisation"] + " (" + d["what"] + ")" +
              d["capacity"].map(lambda c: f"; as {c}" if c else "") + d["leaning"].map(lambda c: f"; {c}" if c else ""))
    return pd.DataFrame({"record_id": d["mep"].astype(str) + "-" + d["n"].astype(str), "mep_id": d["mep"], "record": record,
                         "source_url": d["link"]})


def edge_cases(scope=None):
    path = COUNTRY / "edge_cases.csv"
    cols = ["case_id", "mep_id", "applies_to", "match_terms", "note", "source_url", "checked_by", "checked_on", "status"]
    if not path.exists():
        return pd.DataFrame(columns=cols)
    d = pd.read_csv(path, **READ)
    d["mep_id"] = d["mep_id"].map(_int)
    d = d[d["mep_id"].isna() | _in(scope, d["mep_id"])]
    d["match_terms"] = d["match_terms"].map(lambda s: [x.strip() for x in s.split(";") if x.strip()])
    d["checked_on"] = pd.to_datetime(d["checked_on"], errors="coerce").dt.date
    d["status"] = d["status"].replace("", "active")
    # only checked notes reach MAIA: it shows them as "written and checked by the team" (5 Dec 2026: notes drafted from the account
    # audit are status to_check until the team reads them)
    return d[d["status"] == "active"][cols]


def _theme_cards():
    """(mep_id, platform, label) -> card_id for the theme points on the member cards."""
    return {(_int(m.get("mep_id")), str(m.get("platform", "")).lower(), m.get("theme")): cid
            for cid, _, m in card_records() if m.get("category") == "comments_theme"}


def themes(scope=None):
    d = pd.read_csv(CLUSTERING / "clusters.csv", **READ)
    d["mep"] = d["member_id"].map(lambda s: _int(s.rsplit("-", 1)[1]))
    d = d[_in(scope, d["mep"])]
    cards = _theme_cards()
    return pd.DataFrame({
        "theme_key": d["mep"].astype(str) + ":" + d["platform"] + ":" + d["cluster_id"], "mep_id": d["mep"],
        "platform": d["platform"], "cluster_id": d["cluster_id"], "label": d["label"], "description": d["description"],
        "stance": d["stance"], "share": pd.to_numeric(d["share"], errors="coerce"), "comments": d["comments"].map(_int),
        "cohesion": pd.to_numeric(d["cohesion"], errors="coerce"), "example": d["example"],
        "card_id": [cards.get((m, p, l)) for m, p, l in zip(d["mep"], d["platform"], d["label"])]})


def member_summaries(scope=None):
    d = pd.read_csv(CLUSTERING / "member_analysis.csv", **READ)
    d["mep"] = d["member_id"].map(lambda s: _int(s.rsplit("-", 1)[1]))
    d = d[_in(scope, d["mep"])]
    mood = {_int(m.get("mep_id")): {k: float(m.get(f"pct_{k}") or 0) for k in ("supportive", "mixed", "neutral", "critical")}
            for _, _, m in card_records() if m.get("category") == "comments_overview"}
    return pd.DataFrame({"mep_id": d["mep"], "posts_about": d["posts_about"], "loved_for": d["loved_for"],
                         "criticised_for": d["criticised_for"], "caveats": d["caveats"],
                         "mood": [json.dumps(mood.get(m)) if mood.get(m) else None for m in d["mep"]]})


KINDS = {"profile": "profile", "comments_overview": "overview", "comments_posts_about": "posts_about",
         "comments_loved_for": "loved_for", "comments_criticised_for": "criticised_for", "comments_platform": "platform",
         "comments_theme": "theme", "evidence": "evidence", "plenary": "plenary"}
CARD_META_DROP = ("member_id", "name_en", "political_group", "national_party", "member_state", "facebook", "instagram", "x",
                  "linkedin", "section", "category", "age", "committees", "mep_id")


def cards(scope=None):
    theme_key = {}
    t = pd.read_csv(CLUSTERING / "clusters.csv", usecols=["member_id", "platform", "cluster_id", "label"], **READ)
    for slug, p, cid, label in zip(t["member_id"], t["platform"], t["cluster_id"], t["label"]):
        mep = _int(slug.rsplit("-", 1)[1])
        theme_key[(mep, p, label)] = f"{mep}:{p}:{cid}"
    rows = []
    for cid, doc, m in card_records():
        mep = _int(m.get("mep_id"))
        if mep not in _scope(scope):
            continue
        platform = str(m.get("platform", "")).lower() or None
        rows.append({"card_id": cid, "mep_id": mep, "kind": KINDS.get(m.get("category"), m.get("category")), "platform": platform,
                     "theme_key": theme_key.get((mep, platform, m.get("theme"))) if m.get("category") == "comments_theme" else None,
                     "text": doc, "meta": json.dumps({k: v for k, v in m.items() if k not in CARD_META_DROP}, ensure_ascii=False)})
    return pd.DataFrame(rows)


def _own_post_platforms():
    """EU_TPD_dashboard's one list of platforms with own-post deliveries (1_social_media/own_post_platforms.py), read from its file."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("eu_own_post_platforms", SOCIAL / "own_post_platforms.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# the MEPs' own posts with their text, per platform (rows, not columns): (file, comment-count column). LinkedIn's posts come with its
# comment collection; every other platform is a post delivery merged by own_posts.py (X, Facebook, …: a new one is one entry there)
_OWN = _own_post_platforms()


def _in_dashboard_period(posted, mep):
    """The dashboard's period (EU_TPD_dashboard 2_dashboard/config.json, own_post_platforms.period): MAIA holds only the posts the
    dashboard counts, so it never quotes or counts a post the dashboard leaves out."""
    start, end = _OWN.period(SOURCE)
    day = posted.dt.strftime("%Y-%m-%d")
    theirs = commissioners()[1]   # (the Commissioners' own period: their first collected post to their last)
    ours = mep.isin(commissioner_ids())
    return day.notna() & ((~ours & (day >= start) & ((day <= end) if end else True))
                          | (ours & (day >= theirs.get("start", "")) & (day <= theirs.get("end", ""))))


OWN_POSTS = [("linkedin", SOCIAL / "LI_translated_comments" / "linkedin_posts_translated.csv", "comments"),
             ("linkedin", SOCIAL / "LI_translated_comments" / "commissioner_posts_translated.csv", "comments"),
             *((p, Path(_OWN.merged_path(p)), "comments_total") for p in _OWN.PLATFORMS)]


def platform_posts(scope=None):
    """Every own post with words to read (a post that is only links, mentions or emoji counts on the dashboard, but has no text)."""
    frames = []
    for platform, path, comments in OWN_POSTS:
        if not path.exists():
            continue
        d = pd.read_csv(path, **READ)
        d["mep"] = d["mep_id"].map(_int)
        d = d[d["mep"].notna() & _in(scope, d["mep"]) & (d["text_en"].str.strip() != "")]
        frames.append(pd.DataFrame({"mep_id": d["mep"].astype(int), "platform": platform, "post_id": d["post_id"],
                                    "posted_at": pd.to_datetime(d["post_created_at_utc"], utc=True, errors="coerce"), "url": d["post_url"],
                                    "text_en": d["text_en"], "text_original": d["text_original"].replace("", None),
                                    "comments": d[comments].map(_int)}))
    cols = ["mep_id", "platform", "post_id", "posted_at", "url", "text_en", "text_original", "comments"]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    if len(out):
        out = out[_in_dashboard_period(out["posted_at"], out["mep_id"])]
    return out.drop_duplicates(["platform", "post_id"])


# the topics of the MEPs' own posts, as the dashboard shows them: every platform with own-post deliveries (the EU pipeline's one list,
# own_post_platforms.py: X, Facebook, YouTube, …) from the post-topic pipeline's summary (label, share of the posts with words, posts,
# description) and its member files (the post ids, a few examples); LinkedIn from people.json's audience summary (la.tp: the same four
# fields, no post ids, so LinkedIn posts carry no topic). Facebook and X were listed here by hand, and YouTube's topics were left out
# (30 Nov 2026)
POST_TOPICS = SOURCE / "5_member_analysis" / "post_topics"
PLATFORM_NAMES = {"linkedin": "LinkedIn", **{p: _OWN.PLATFORMS[p]["name"] for p in _OWN.PLATFORMS}}


def _topic_files():
    """(platform, mep_id, the summary's topics [label, share, posts, description], the member file's topics) per MEP and platform."""
    for platform in _OWN.PLATFORMS:
        path = POST_TOPICS / platform / f"{platform}_post_topics.json"
        if not path.exists():
            continue
        for mep, m in json.load(open(path, encoding="utf-8")).get("meps", {}).items():
            f = POST_TOPICS / platform / "members" / f"{mep}.json"
            detail = json.load(open(f, encoding="utf-8")).get("topics", []) if f.exists() else []
            yield platform, _int(mep), m.get("tp") or [], detail
    for p in people():
        if (p.get("la") or {}).get("tp"):
            yield "linkedin", _int(p.get("mep")), p["la"]["tp"], []


def _ids(v):
    return [str(x) for x in (ast.literal_eval(v) if isinstance(v, str) else v or [])]


def post_topics(scope=None):
    who = members(scope).set_index("mep_id")
    state = {code: name for name, code in country_codes().items()}
    rows = []
    for platform, mep, tp, detail in _topic_files():
        if mep not in who.index:
            continue
        m = who.loc[mep]
        by_label = {t.get("label"): t for t in detail}
        for i, (label, share, posts, description) in enumerate(tp, 1):
            t = by_label.get(label, {})
            ex = t.get("examples")
            ex = ast.literal_eval(ex) if isinstance(ex, str) else ex
            rows.append({
                "topic_key": f"{mep}-{t.get('topic_id') or f'{platform}-{i}'}", "mep_id": mep, "platform": platform, "label": label,
                "description": description or None, "share": share, "posts": _int(posts),
                "examples": json.dumps((ex or [])[:3], ensure_ascii=False),
                # the card style (who · group · party · state | kind | what): the vector matches a question by the MEP as by the topic
                "text": f"{m['name']} · {'European Commission' if m['role'] == 'commissioner' else m['ep_group']} · {m['national_party']} · {state.get(m['member_state'], m['member_state'])} | own post topic | "
                        f"What they post about on {PLATFORM_NAMES.get(platform, platform)}: {label} ({share:g}% of their posts with "
                        f"text, {_int(posts)} posts). {description or ''}".strip()})
    cols = ["topic_key", "mep_id", "platform", "label", "description", "share", "posts", "examples", "text"]
    return pd.DataFrame(rows, columns=cols)


def post_topic_posts(scope=None):
    """(platform, post_id, mep_id, topic_key) for every Facebook / X post a topic lists (maia-db post_topic_posts)."""
    rows = []
    for platform, mep, tp, detail in _topic_files():
        if platform == "linkedin" or mep not in _scope(scope):
            continue
        labels = {x[0] for x in tp}
        for i, t in enumerate(detail, 1):
            if t.get("label") in labels:
                rows += [(platform, pid, mep, f"{mep}-{t.get('topic_id') or f'{platform}-{i}'}") for pid in _ids(t.get("post_ids"))]
    return pd.DataFrame(rows, columns=["platform", "post_id", "mep_id", "topic_key"]).drop_duplicates(["platform", "post_id"])


def linkedin_audience(scope=None):
    rows = []
    for p in people():
        la, mep = p.get("la"), _int(p.get("mep"))
        if not la or mep not in _scope(scope):
            continue
        keep = {k: la.get(k) for k in ("n", "r", "c", "pe", "og", "sg", "in", "org", "top", "cmt", "inf", "meps", "tob", "lim")}
        rows.append({"mep_id": mep, "account": p.get("liu"), "summary": json.dumps(keep, ensure_ascii=False)})
    return pd.DataFrame(rows, columns=["mep_id", "account", "summary"])


# ---------------------------------------------------------------------------------------------------------------------------
def comment_key(original, english):
    """The tags' key (5_member_analysis/audit/comment_tags.comment_key)."""
    return hashlib.sha256(f"{original}\x1f{english}".encode("utf-8")).hexdigest()[:24]


def _tags(platform, keys):
    """kind and stance for these comment keys, read in chunks from the platform's tag file (no full load)."""
    path = TAGS / f"{platform}.csv"
    if not path.exists() or not keys:
        return {}
    found = {}
    for chunk in pd.read_csv(path, usecols=["key", "kind", "stance"], chunksize=500_000, dtype=str, keep_default_na=False):
        hit = chunk[chunk["key"].isin(keys)]
        found.update({k: (kd, st) for k, kd, st in zip(hit["key"], hit["kind"], hit["stance"])})
        if len(found) == len(keys):
            break
    return found


ROUNDED = re.compile(r"\d(\.\d+)?E\+\d+")   # a long number as a spreadsheet saves it: 919882914418360 -> 9.19883E+14


def whole_post_ids(rows, when, own_posts=None):
    """rows' post_id with the ids a spreadsheet rounded made whole again (28 Dec 2026: 22 reels of one Facebook file, 1,368
    comments that no post could find). The number is taken from the MEP's own posts (a post's id, or the number in its link: the
    comments carry either), and only where one single post has both the rounded number and the comment's post time (`when`: that
    column). An id that fits none or several stays as it is, and is reported."""
    ids = rows["post_id"].fillna("")
    bad = ids.str.fullmatch(ROUNDED.pattern)
    if not bad.any():
        return rows["post_id"]
    posts_ = posts(set(rows.loc[bad, "mep_id"])) if own_posts is None else own_posts
    numbers = {}
    for m, p, pid, url, at in zip(posts_["mep_id"], posts_["platform"], posts_["post_id"], posts_["url"], posts_["posted_at"]):
        for n in {str(pid), *re.findall(r"/(?:reels?|videos)/(?:[^/?]+/)?(\d+)", str(url))}:
            if n.isdigit():
                numbers.setdefault((m, p, float(f"{int(n):.5E}"), at), set()).add(n)
    out, lost = rows["post_id"].copy(), set()
    for i in rows.index[bad]:
        fits = numbers.get((rows.at[i, "mep_id"], rows.at[i, "platform"], float(ids[i]), rows.at[i, when]), set())
        if len(fits) == 1:
            out[i] = next(iter(fits))
        else:
            lost.add((rows.at[i, "mep_id"], rows.at[i, "platform"], ids[i]))
    if lost:
        print(f"  {len(lost)} rounded post ids fit no single post and stay as they are: {sorted(lost)[:5]}")
    return out


def comments(scope=None):
    """Every kept comment (analysis_eligible) of the MEPs in scope, with its theme and its tags. Never commenter names."""
    slugs = slug_of()
    meps = sorted(_scope(scope))
    frames = []
    for mep in meps:
        path = CLUSTERING / "members" / f"{slugs.get(mep)}_comments.csv"
        if mep not in slugs or not path.exists():
            continue
        d = pd.read_csv(path, usecols=["platform", "post_id", "post_created_at_utc", "comment_created_at_utc", "text_original",
                                       "text_en", "likes", "repeat_copies", "analysis_eligible", "cluster_id"], **READ)
        d = d[d["analysis_eligible"] == "True"]
        posted = pd.to_datetime(d["post_created_at_utc"], utc=True, errors="coerce")
        commented = pd.to_datetime(d["comment_created_at_utc"], utc=True, errors="coerce")
        frames.append(pd.DataFrame({
            "comment_key": [comment_key(o, e) for o, e in zip(d["text_original"], d["text_en"])], "mep_id": mep,
            "platform": d["platform"], "post_id": d["post_id"].replace("", None), "posted_at": posted,
            "commented_at": commented.where(commented.notna(), posted), "likes": d["likes"].map(_int),
            "repeat_copies": d["repeat_copies"].map(_int),
            "theme_key": [f"{mep}:{p}:{c}" if c else None for p, c in zip(d["platform"], d["cluster_id"])],
            "text_en": d["text_en"], "text_original": d["text_original"].replace("", None)}))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["comment_key", "mep_id", "platform", "post_id", "posted_at", "commented_at", "likes", "repeat_copies",
                 "theme_key", "text_en", "text_original"])
    out = out.drop_duplicates(["mep_id", "platform", "comment_key"])   # the same text twice under one MEP: one row
    out["post_id"] = whole_post_ids(out, "posted_at")
    for platform, part in out.groupby("platform", sort=False):
        tags = _tags(platform, set(part["comment_key"]))
        out.loc[part.index, "kind"] = [tags.get(k, ("", ""))[0] or None for k in part["comment_key"]]
        out.loc[part.index, "stance"] = [tags.get(k, ("", ""))[1] or None for k in part["comment_key"]]
    return out


# The copies step 1 set aside as repeats (EU_TPD_dashboard 5_member_analysis/preprocessing/comment_repeats.py: the same English
# comment under the same MEP on a platform counts once): in 1_social_media/cleaned_comments/<platform>_comments_not_usable.csv,
# validation_reason "repeated_text". Per platform: (English text, when, post id, post link). Facebook has no comment date (the post's)
# and only the page's address (no post link: maia-db's api.post_link finds it from the post id); YouTube's post is the video.
# Never the author columns.
REPEAT_FILES = SOCIAL / "cleaned_comments"
REPEAT_COLUMNS = {
    "facebook": ("translated_comment", "post_created_at_utc", "fixed_post_id", None),
    "instagram": ("translated_comment", "timestamp", "post_id", "post_url"),
    "linkedin": ("translated_comment", "comment_created_at_utc", "post_id", "post_url"),
    "tiktok": ("translated_text", "published_at", "post_id", "post_url"),
    "x": ("translated_comment", "comment_created_at_utc", "post_id", "post_url"),
    "youtube": ("translated_text", "comment_published_at", "video_id", None),
}


@lru_cache(maxsize=1)
def _repeat_rule():
    """Step 1's own text_key (the same comment = the same letters and digits, case ignored), read from its file: one rule."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "eu_comment_repeats", SOURCE / "5_member_analysis" / "preprocessing" / "comment_repeats.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.text_key


@lru_cache(maxsize=len(REPEAT_COLUMNS))
def _repeat_rows(platform):
    """Every set-aside copy on one platform (read once per process: a load in batches reads each file once)."""
    english, when, post, link = REPEAT_COLUMNS[platform]
    path = REPEAT_FILES / f"{platform}_comments_not_usable.csv"
    if not path.exists():
        return pd.DataFrame(columns=["mep_id", "platform", "key", "text_en", "commented_at", "post_id", "post_url"])
    parts = []
    for chunk in pd.read_csv(path, usecols=["member_id", "validation_reason", english, when, post] + ([link] if link else []),
                             chunksize=500_000, **READ):
        c = chunk[chunk["validation_reason"] == "repeated_text"]
        parts.append(pd.DataFrame({
            "mep_id": c["member_id"].str.rsplit("-", n=1).str[-1].map(_int), "platform": platform,
            "text_en": c[english],
            "commented_at": pd.to_datetime(c[when], utc=True, errors="coerce", format="mixed"),
            "post_id": c[post].replace("", None),
            "post_url": c[link].replace("", None) if link else None}))
    out = pd.concat(parts, ignore_index=True)
    out["key"] = out["text_en"].map(_repeat_rule())
    return out


def comment_repeats(scope=None, kept_comments=None):
    """The "+n similar" copies under each kept comment: each copy linked to the comment kept (same MEP, platform and text by
    step 1's rule). Only comments with repeat_copies > 1 have copies. Copies whose kept comment isn't loaded are left out."""
    c = kept_comments if kept_comments is not None else comments(scope)   # (a load passes the comments it just read)
    kept = c[c["repeat_copies"].fillna(1) > 1]
    rule = _repeat_rule()
    link = {(m, p, rule(t)): k for m, p, t, k in zip(kept["mep_id"], kept["platform"], kept["text_en"], kept["comment_key"])}
    frames = []
    for platform in REPEAT_COLUMNS:
        rows = _repeat_rows(platform)
        rows = rows[rows["mep_id"].isin(_scope(scope))]
        keys = [link.get((m, platform, k)) for m, k in zip(rows["mep_id"], rows["key"])]
        rows = rows.assign(comment_key=keys)
        frames.append(rows[rows["comment_key"].notna()])
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out["post_id"] = whole_post_ids(out, "commented_at")   # (Facebook's only date is the post's)
    return out[["comment_key", "mep_id", "platform", "text_en", "commented_at", "post_id", "post_url"]].reset_index(drop=True)
