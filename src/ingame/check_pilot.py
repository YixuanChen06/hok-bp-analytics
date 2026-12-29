"""Audit pilot identities and produce a separate end-of-game reference sheet."""

import json
import pandas as pd
from src.config import RAW
from src.ingame.validate_milestones import DIR, ANCHORS, master, read, check


def audit():
    pilot = read(DIR / "pilot_10.csv")
    ref = master()
    raw = {}
    path = next(RAW.rglob("battles.jsonl"))
    with path.open(encoding="utf8") as f:
        for row in f:
            game = json.loads(row)
            raw[game["battle_id"]] = game
    out = []
    for mid, rows in pilot.groupby("match_id", sort=False):
        r = ref.loc[mid]
        g = raw[mid]
        for k in ["series_id", "tournament", "match_date", "outcome_y_blue"]:
            check(rows[k].eq(r[k]).all(), mid + " " + k)
        check(
            g["match_id"] == r.series_id
            and g["duration_sec"] == int(r.duration_sec)
            and int(g["winner_side"] == "blue") == int(r.outcome_y_blue),
            mid,
        )
        check(
            list(zip(rows.event_type, rows.t_sec.astype(int)))
            == [(k, t) for k, t in ANCHORS.items() if t < g["duration_sec"]],
            mid + " 锚点不符",
        )
        out.append(
            dict(
                match_id=mid,
                series_id=r.series_id,
                date=r.match_date,
                game=r.game,
                blue=r.blue,
                red=r.red,
                raw_team_order_matches=g["blue"]["team"] == r.blue
                and g["red"]["team"] == r.red,
                duration_sec=r.duration_sec,
                anchors=len(rows),
                winner_side=g["winner_side"],
                **{
                    "end_" + s + "_" + stat: g["stats"][s][stat]
                    for s in ("blue", "red")
                    for stat in ("gold", "kills", "towers")
                }
            )
        )
    result = pd.DataFrame(out)
    result.to_csv(DIR / "pilot_end_reference.csv", index=False)
    print(
        len(result),
        "局",
        len(pilot),
        "锚点，原队名顺序需核查",
        sum(~result.raw_team_order_matches),
        "局",
    )


if __name__ == "__main__":
    audit()
