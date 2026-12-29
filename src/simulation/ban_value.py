from collections import Counter
from datetime import date, timedelta
from scipy.special import expit
from src.models.fm import Model
from src.config import SIDES, SCALE


def rank(model, g, prior, opp, counts, n, league, total):
    own = [
        model.idx[a["id"]] for a in prior if a["action"] == "pick" and a["side"] == opp
    ]
    enemies = [
        model.idx[a["id"]] for a in prior if a["action"] == "pick" and a["side"] != opp
    ]
    sign = 1 if opp == "blue" else -1
    z = sign * (model.theta[0] + model.theta[1] * g["diff"] / SCALE)

    def add(j, allies, foes):
        w = model.theta[j + 2]
        if model.level == 2:
            w += model.within[j, allies].sum() + model.against[j, foes].sum()
        return w

    z += sum(add(j, own[:i], enemies) for i, j in enumerate(own))
    z -= sum(add(j, enemies[:i], []) for i, j in enumerate(enemies))
    forbidden = {a["id"] for a in prior} | set(g["locked"][opp])
    out = []
    for h in sorted(league.keys() - forbidden):
        affinity = (counts[h] + 25 * league[h] / total) / (n + 25)
        gain = expit(z + add(model.idx[h], own, enemies)) - expit(z)
        if gain > 0:
            out.append(
                dict(
                    id=h,
                    n=n,
                    picks=counts[h],
                    affinity=affinity,
                    gain=gain,
                    value=gain * affinity,
                )
            )
    return sorted(out, key=lambda x: -x["value"])[:3]


def examples(folds, h):
    out = []
    for tr, v in folds[-2:]:
        cutoff = str(date.fromisoformat(v[0]["date"]) - timedelta(days=90))
        rows = [
            (g[s]["team_id"], g["picks"][s])
            for g in tr
            if g["date"] >= cutoff
            for s in SIDES
        ]
        league = Counter(x for _, a in rows for x in a)
        models = {("M1" if i == 1 else "M2a"): Model(h, i).fit(tr) for i in (1, 2)}
        seen = set()
        for g in reversed(v):
            if not g["history_ok"] or g["match_id"] in seen:
                continue
            seen.add(g["match_id"])
            rounds = set()
            for i, a in enumerate(g["draft"]):
                if a["action"] != "ban":
                    continue
                prior = g["draft"][:i]
                phase = 1 + int(any(x["action"] == "pick" for x in prior))
                opp = "red" if a["side"] == "blue" else "blue"
                if (phase, opp) in rounds:
                    continue
                rounds.add((phase, opp))
                team = g[opp]
                pool = [p for t, p in rows if t == team["team_id"]]
                c = Counter(x for p in pool for x in p)
                out.append(
                    dict(
                        battle=g["battle_id"],
                        series=g["match_id"],
                        date=g["date"],
                        game=g["game_no"],
                        opponent=team["team"],
                        ban_team=g[a["side"]]["team"],
                        phase=phase,
                        step=i + 1,
                        actual=a["id"],
                        prior=[x["id"] for x in prior],
                        locked=g["locked"][opp],
                        **{
                            k: rank(m, g, prior, opp, c, len(pool), league, len(rows))
                            for k, m in models.items()
                        }
                    )
                )
    return out
