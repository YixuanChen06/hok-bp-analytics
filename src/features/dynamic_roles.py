from collections import Counter, defaultdict

roles = dict(对抗路="top", 打野="jungle", 中路="mid", 发育路="adc", 游走="support")


def audit(games, heroes, players):
    counts = defaultdict(Counter)
    for g in games:
        for _, hero, _, lane in players.get(g["battle_id"], {}).get("players", []):
            if lane in roles:
                counts[hero][roles[lane]] += 1
    static = {h["name"] for h in heroes.values() if h["secondary_roles"]}
    rows = {}
    for name, c in counts.items():
        n = c.total()
        rows[name] = dict(
            n=n,
            primary=c.most_common(1)[0][0],
            counts=c,
            shares={k: v / n for k, v in c.items()},
        )
    flex = {
        k
        for k, r in rows.items()
        if r["n"] >= 15 and sum(x >= 0.15 for x in r["shares"].values()) >= 2
    }
    return dict(
        end=games[-1]["date"],
        static_n=len(static),
        dynamic_n=len(flex),
        added=sorted(flex - static),
        removed=sorted(static - flex),
        heroes=rows,
    )
