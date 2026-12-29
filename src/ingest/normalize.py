from collections import defaultdict, Counter
import csv
from src.config import META, SIDES

# Only stable IDs are merged. Display names alone are ambiguous (e.g. NOVA).
TEAM_ALIASES = {
    "10001": ["QGhappy", "重庆QGhappy"],
    "10003": ["TS", "WB.TS"],
    "10017": ["广州TTG.XQ", "XQ"],
}
TAGS = {
    "张飞": "开团|保护",
    "牛魔": "开团|控制",
    "蔡文姬": "回复",
    "白起": "开团|控制",
    "大乔": "转线",
    "孙膑": "加速",
    "后羿": "持续输出",
    "张良": "压制",
    "东皇太一": "压制",
    "鬼谷子": "开团|控制",
}

ROLES = dict(
    zip("对抗路 打野 中路 发育路 游走".split(), "top jungle mid adc support".split())
)
COLORS = dict(
    zip(ROLES.values(), ["#D97706", "#059669", "#805AD5", "#DC4960", "#0284C7"])
)


def normalize(games, names, players, cutoff):
    teams = {}
    lanes = defaultdict(Counter)
    for g in games:
        for s in SIDES:
            t = g[s]
            team = teams.setdefault(
                t["team_id"],
                dict(team_id=t["team_id"], team_name=t["team"], aliases=set()),
            )
            team["team_name"] = t["team"]
            team["aliases"].update(filter(None, [t["team"], t["abbr"]]))
        if g["date"] < cutoff and g["status"] == "regular":
            for _, h, _, lane in players[g["battle_id"]]["players"]:
                if lane in ROLES:
                    lanes[h][ROLES[lane]] += 1
    for t in teams.values():
        t["aliases"] = sorted(t["aliases"].union(TEAM_ALIASES.get(t["team_id"], [])))
    if not META.exists():
        META.parent.mkdir(exist_ok=True, parents=True)
        with META.open("w", encoding="utf-8-sig", newline="") as f:
            out = csv.writer(f)
            out.writerow(
                "id name short_name primary_role secondary_roles tags role_color".split()
            )
            for i, r in names.items():
                h = r["hero"]
                counts = lanes[h]
                role = (
                    counts.most_common(1)[0][0]
                    if counts
                    else {"阿轲": "jungle", "王维": "mid", "米莱狄": "mid"}.get(h, "")
                )
                others = [
                    k
                    for k, n in counts.most_common()[1:]
                    if n >= 0.15 * sum(counts.values())
                ]
                out.writerow(
                    [
                        i,
                        h,
                        h,
                        role,
                        "|".join(others),
                        TAGS.get(h, ""),
                        COLORS.get(role, ""),
                    ]
                )
    with META.open(encoding="utf-8-sig") as f:
        heroes = {r["id"]: r for r in csv.DictReader(f)}
    for r in heroes.values():
        for k in ["secondary_roles", "tags"]:
            r[k] = list(filter(None, r[k].split("|")))
        if r["primary_role"] not in COLORS:
            raise ValueError(f"请在 {META} 补充分路 {r['name']}")
    if names.keys() != heroes.keys():
        raise ValueError("英雄模板与数据版本不符")
    return teams, heroes


def align_sides(games, players):
    """Vote by previous series involving each player, excluding today's matches."""
    from itertools import groupby
    from collections import deque

    history = defaultdict(lambda: deque(maxlen=10))
    for _, day in groupby(games, key=lambda g: g["date"]):
        seen = {}
        for g in day:
            b, r = (g[s]["team_id"] for s in SIDES)
            votes = []
            for s, _, player, _ in players[g["battle_id"]]["players"]:
                if not player:
                    continue
                seen[player, g["match_id"]] = {b, r}
                for pair in reversed(history[player]):
                    if (b in pair) != (r in pair):
                        votes.append(1 if (s == "blue") == (b in pair) else -1)
                        break
            g["votes"] = sum(votes)
            g["alignment"] = "unknown" if abs(sum(votes)) < 3 else "original"
            if sum(votes) <= -3:
                g["alignment"] = "swapped"
                for key in ["team", "team_id", "abbr", "score"]:
                    g["blue"][key], g["red"][key] = g["red"][key], g["blue"][key]
        for (player, _), pair in seen.items():
            history[player].append(pair)


def reconcile(games):
    """Post-hoc audit only. Never use match scores for inference."""
    from itertools import groupby

    for match, rows in groupby(games, key=lambda g: g["match_id"]):
        series = list(rows)
        state = "unknown"
        if all(
            g["alignment"] != "unknown" and g["winner_side"] in SIDES for g in series
        ):
            wins = Counter(g[g["winner_side"]]["team_id"] for g in series)
            ok = all(
                wins[series[0][s]["team_id"]] == series[0][s]["score"] for s in SIDES
            )
            state = "consistent" if ok else "mismatch"
        yield dict(match_id=match, check=state)
