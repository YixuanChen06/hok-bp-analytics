from collections import defaultdict, Counter
from itertools import groupby
from src.config import ALPHA, K, BASE, SCALE, SIDES


def rate(games, teams):
    ratings = defaultdict(lambda: BASE)
    history = defaultdict(list)
    finished = set()
    for season, rows in groupby(games, key=lambda g: g["season"]):
        if season in finished:
            raise ValueError("赛事时间交叠，请定义重置边界")
        finished.add(season)
        for t in ratings:
            ratings[t] = BASE + ALPHA * (ratings[t] - BASE)
        played, wins = Counter(), Counter()
        for _, day in groupby(rows, key=lambda g: g["date"]):
            changes = Counter()
            for g in day:
                b, r = [g[s]["team_id"] for s in SIDES]
                g["elo_blue"], g["elo_red"] = ratings[b], ratings[r]
                g["diff"] = ratings[b] - ratings[r]
                change = K * (g["y"] - 1 / (1 + 10 ** (-g["diff"] / SCALE)))
                changes[b] += change
                changes[r] -= change
                played.update([b, r])
                wins[b if g["y"] else r] += 1
            for t, v in changes.items():
                ratings[t] += v
        for t in played:
            history[t].append(
                dict(season_id=season, elo=ratings[t], games=played[t], wins=wins[t])
            )
    return [
        dict(**teams[t], latest_elo=h[-1]["elo"], season_history=h)
        for t, h in history.items()
    ]
