import argparse
from collections import Counter
import pandas as pd
from src import config
from src.ingest.load_raw import load
from src.ingest.normalize import normalize, align_sides, reconcile
from src.features.context import annotate
from src.features.elo import rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    smoke = parser.parse_args().smoke_test
    games, names, players = load()
    align_sides(games, players)
    annotate(games)
    print(Counter(g["status"] for g in games), Counter(g["alignment"] for g in games))
    regular = [g for g in games if g["status"] == "regular"]
    cutoff = min(g["date"] for g in regular if g["season"] == regular[-1]["season"])
    teams, heroes = normalize(games, names, players, cutoff)
    if smoke:
        config.REPORT = config.REPORT / "smoke"
        config.WEB = config.REPORT / "web/data"
        config.REPORT.mkdir(exist_ok=True)
        seasons = list(dict.fromkeys(g["season"] for g in regular))[-5:]
        regular = [g for g in regular if g["season"] in seasons]
    timeline = rate(regular, teams)
    checks = pd.DataFrame(reconcile(games))
    checks.to_csv(config.REPORT / "series_check.csv", index=False)
    print("score audit", Counter(checks.check))
    fields = "battle_id match_id date season bo game_no order status blind mirror suspect_forfeit alignment votes history_ok global locked elo_blue elo_red".split()
    audit = pd.DataFrame(
        [
            dict(
                **{k: g.get(k) for k in fields},
                blue=g["blue"]["team_id"],
                red=g["red"]["team_id"]
            )
            for g in games
        ]
    )
    audit.to_csv(config.REPORT / "audit.csv", index=False)
    from src.models.ablation import evaluate
    from src.export.build_web_json import export

    export(regular, heroes, timeline, evaluate(regular, heroes, smoke))


if __name__ == "__main__":
    main()
