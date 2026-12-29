from collections import defaultdict
import numpy as np
from src.analytics.stats import interval, draws
from src.config import SIDES


def residuals(games, oof):
    rows = defaultdict(list)
    names = {}
    for g in games:
        p = oof.at[g["battle_id"], "M1"]
        for s, sign in zip(SIDES, [1, -1]):
            t = g[s]["team_id"]
            names[t] = g[s]["team"]
            for season in ("all", g["season"]):
                rows[season, t].append(
                    (g["match_id"], sign * (g["y"] - p), sign * g["bp_delta"])
                )
    result = []
    for (season, t), values in rows.items():
        ids, r, b = zip(*values)
        n = len(r)
        a = np.column_stack([r, b])
        boot = np.array(
            [[*a[i].mean(0), a[i, 0].sum() / (len(i) + 25)] for i in draws(ids)]
        )
        result.append(
            dict(
                team=names[t],
                team_id=t,
                season=season,
                n=n,
                series=len(set(ids)),
                raw=np.mean(r),
                shrunk=sum(r) / (n + 25),
                bp=np.mean(b),
                ci=interval(boot[:, 2]),
                raw_ci=interval(boot[:, 0]),
                bp_ci=interval(boot[:, 1]),
            )
        )
    return result


# Transparent heuristic tags, assigned without using results or observed duration.
phase = {
    "前期": ["裴擒虎", "兰陵王", "橘右京", "周瑜", "东皇太一", "百里玄策"],
    "中期": ["不知火舞", "上官婉儿", "娜可露露", "孙策", "沈梦溪", "马超"],
    "后期": ["孙尚香", "伽罗", "鲁班七号", "黄忠", "干将莫邪", "女娲"],
}


def duration(games, h):
    rows = defaultdict(lambda: [[] for _ in range(4)])
    valid = 0
    for g in games:
        t = g.get("duration_sec")
        if not t or t <= 0:
            continue
        valid += 1
        b = sum(t >= k for k in (720, 960, 1200))
        for s, y in zip(SIDES, [g["y"], 1 - g["y"]]):
            names = {h[x]["name"] for x in g["picks"][s]}
            score = {k: len(names.intersection(v)) for k, v in phase.items()}
            top = [k for k, v in score.items() if v == max(score.values())]
            if len(top) == 1:
                names.add(top[0])
            for k in names:
                rows[k][b].append(y)

    def rate(a):
        n = len(a)
        if not n:
            return dict(n=0, wr=None, ci=None)
        p = np.mean(a)
        z = 1.96
        mid = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
        return dict(n=n, wr=p, ci=[mid - half, mid + half])

    return dict(
        n=valid, tags=phase, groups={k: list(map(rate, v)) for k, v in rows.items()}
    )
