"""Platform cards: one record per MEP, platform and kind of point (LinkedIn first), as the dashboard exports them
(2_dashboard/export_platform_cards.py -> output/chroma/platform_cards.jsonl, beside member_cards.jsonl). Read as they are:
the cards are written there, not here."""
import json

import pandas as pd

from .config import SOURCE
from .sources import _int, _scope

CHROMA = SOURCE / "2_dashboard" / "output" / "chroma"
JSONL = (CHROMA / "platform_cards.jsonl", CHROMA / "commissioner_platform_cards.jsonl")   # the MEPs', the Commissioners'
# who the card is about is in the columns (mep_id) and in the member's row; the rest of the metadata is kept in meta
IDENTITY = ("mep_id", "name_en", "political_group", "national_party", "member_state", "platform", "category")


def platform_cards(scope=None):
    rows, keep = [], _scope(scope)
    for path in JSONL:
        for line in path.open(encoding="utf-8") if path.exists() else []:
            r = json.loads(line)
            md = r["metadata"]
            mep = _int(md.get("mep_id"))
            if mep not in keep:
                continue
            rows.append({"card_id": r["id"], "mep_id": mep, "platform": md["platform"], "kind": md["category"], "text": r["document"],
                         "meta": json.dumps({k: v for k, v in md.items() if k not in IDENTITY}, ensure_ascii=False)})
    return pd.DataFrame(rows, columns=["card_id", "mep_id", "platform", "kind", "text", "meta"])
