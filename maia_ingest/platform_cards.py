"""Platform cards: one card per MEP per platform with their own posts (LinkedIn first), matched by mep_id, as points
in plain English. Built from the LinkedIn data the dashboard already matched to MEPs (2_dashboard/output/people.json, 'la'),
so no AI calls. Named engagers are shown, as on the dashboard (decided 23 Nov 2026)."""
import json

import pandas as pd

from .sources import _int, people


def _pct(x):
    try:
        return f"{float(x):.0f}%"
    except (TypeError, ValueError):
        return "?"


def linkedin_points(person):
    la, name, mep = person["la"], person.get("n", ""), _int(person.get("mep"))
    base = {"source": "LinkedIn", "posts": la.get("n"), "reactions": la.get("r"), "comments": la.get("c"),
            "post_dates": la.get("pd"), "account": person.get("liu")}
    points = []
    topics = [t for t in (la.get("tp") or []) if t and t[0]]
    if topics:
        text = (f"What {name} posts about on LinkedIn ({la.get('n', '?')} posts): "
                + "; ".join(f"{t[0]} ({_pct(t[1])} of posts): {t[3] if len(t) > 3 and t[3] else ''}".rstrip(": ") for t in topics[:6]))
        points.append(("posts_about", text))
    seg = [s for s in (la.get("sg") or []) if s and s[0]]
    ind = [s for s in (la.get("in") or []) if s and s[0]]
    org = [o[0] for o in (la.get("org") or []) if o and o[0]]
    top = [t for t in (la.get("top") or []) if t and t[0]]
    if seg or ind or org or top:
        parts = []
        if seg:
            parts.append("by role: " + ", ".join(f"{s[0]} ({_pct(s[1])})" for s in seg[:5]))
        if ind:
            parts.append("by industry: " + ", ".join(f"{s[0]} ({_pct(s[1])})" for s in ind[:5]))
        if org:
            parts.append("organisations: " + ", ".join(org[:8]))
        if top:
            parts.append("people who engage most: " + "; ".join(f"{t[0]}" + (f" ({t[1]})" if len(t) > 1 and t[1] else "")
                                                               for t in top[:10]))
        points.append(("who_engages", f"Who engages with {name}'s LinkedIn posts ({la.get('r', '?')} reactions, "
                                      f"{la.get('c', '?')} comments): " + "; ".join(parts)))
    tob = la.get("tob") or {}
    ind_e, ctl_e, tposts = tob.get("ind") or [], tob.get("ctl") or [], tob.get("posts") or []
    label = lambda x: x[0] if isinstance(x, list) and x else str(x)   # noqa: E731
    if ind_e or ctl_e or tposts:
        bits = []
        if ind_e:
            bits.append("tobacco-industry people or organisations among the engagers: " + ", ".join(label(x) for x in ind_e[:10]))
        if ctl_e:
            bits.append("tobacco-control people or organisations among the engagers: " + ", ".join(label(x) for x in ctl_e[:10]))
        if tposts:
            bits.append(f"{len(tposts)} of their own posts mention tobacco or nicotine: "
                        + " | ".join(str(x[1] if isinstance(x, list) and len(x) > 1 else x)[:200] for x in tposts[:3]))
        points.append(("tobacco", f"Tobacco on {name}'s LinkedIn: " + "; ".join(bits)))
    else:
        points.append(("tobacco", f"Tobacco on {name}'s LinkedIn: no tobacco-industry or tobacco-control engagers and no posts "
                                  f"mentioning tobacco or nicotine were found (scan of their {la.get('n', '?')} posts)."))
    best = [t for t in (la.get("tpo") or []) if t and len(t) > 1 and t[1]]
    if best:
        points.append(("top_posts", f"{name}'s most-engaged LinkedIn posts: "
                                    + " | ".join(f"{t[0]}: {str(t[1])[:240]}" for t in best[:5])))
    return [{"card_id": f"{mep}-linkedin-{kind}", "mep_id": mep, "platform": "linkedin", "kind": kind, "text": text,
             "meta": json.dumps(base, ensure_ascii=False)} for kind, text in points]


def platform_cards(scope=None):
    rows = []
    for person in people():
        mep = _int(person.get("mep"))
        if person.get("la") and (scope is None or mep in scope):
            rows += linkedin_points(person)
    return pd.DataFrame(rows, columns=["card_id", "mep_id", "platform", "kind", "text", "meta"])
