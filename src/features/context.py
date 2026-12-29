from collections import defaultdict
from itertools import groupby
from src.config import SIDES

STANDARD = {"BRBRbrrbbrRBRBrbbr", "BRBRbrrbbrRBRBRBrbbr"}


def annotate(games):
    for _, series in groupby(games, key=lambda g: g["match_id"]):
        used = defaultdict(set)
        reliable = True
        for number, g in enumerate(series, 1):
            actions = g["draft"]
            order = "".join(
                a["side"][0].upper() if a["action"] == "ban" else a["side"][0]
                for a in actions
            )
            g["order"] = order
            g["global"] = g["bo"] in (3, 5, 7, 9)
            g["picks"] = {
                s: [
                    a["id"] for a in actions if a["side"] == s and a["action"] == "pick"
                ]
                for s in SIDES
            }
            g["locked"] = {
                s: sorted(used[g[s]["team_id"]]) if g["global"] else [] for s in SIDES
            }
            g["mirror"] = bool(set(g["picks"]["blue"]) & set(g["picks"]["red"]))
            g["blind"] = (
                g["bo"] == 7
                and g["game_no"] == 7
                and (g["mirror"] or order not in STANDARD)
            )
            g["suspect_forfeit"] = (
                not g["winner_side"] in SIDES
                or (g["duration_sec"] or 0) < 300
                or "弃权" in str(g["stage"])
            )
            if g["blind"]:
                reason = "blind"
            elif g["suspect_forfeit"]:
                reason = "suspect_forfeit"
            elif (
                number != g["game_no"]
                or g["game_no"] > g["bo"]
                or g["blue"]["team_id"] == g["red"]["team_id"]
            ):
                reason = "invalid_series"
            elif not g["complete"] or not actions:
                reason = "incomplete"
            elif g["alignment"] == "unknown":
                reason = "unknown_team"
            elif order not in STANDARD or any(
                a["n"] != i or a["action"] not in ("ban", "pick")
                for i, a in enumerate(actions, 1)
            ):
                reason = "nonstandard"
            elif len(set(a["id"] for a in actions)) != len(actions):
                reason = "duplicate"
            elif any(set(g["picks"][s]) & set(g["locked"][s]) for s in SIDES):
                reason = "global_repeat"
            else:
                reason = "regular"
            g["status"] = reason
            g["history_ok"] = reliable
            reliable &= reason == "regular"
            g["y"] = int(g["winner_side"] == "blue")
            for s in SIDES:
                used[g[s]["team_id"]].update(g["picks"][s])
