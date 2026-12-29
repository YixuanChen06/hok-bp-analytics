from collections import Counter
from datetime import datetime, timezone
from itertools import groupby
import json
import numpy as np
from src.config import D, HALF_LIFE, WEB, REPORT, SIDES
from src.features.pairwise import Pairs
from src.simulation.what_if import cases


def seasonal(games, heroes):
    rows = []
    for season, batch in groupby(games, key=lambda g: g["season"]):
        batch = list(batch)
        n = len(batch)
        picks, wins, bans = Counter(), Counter(), Counter()
        for g in batch:
            for s in SIDES:
                picks.update(g["picks"][s])
            wins.update(g["picks"][g["winner_side"]])
            bans.update(a["id"] for a in g["draft"] if a["action"] == "ban")
        data = []
        for h in heroes:
            p, b = picks[h], bans[h]
            if not p + b:
                continue
            wr = wins[h] / p if p else None
            data.append(
                dict(
                    id=h,
                    games=p,
                    wins=wins[h],
                    picks=p,
                    bans=b,
                    pick_rate=p / n,
                    ban_rate=b / n,
                    raw_win_rate=wr,
                    delta_p=wr - 0.5 if p else None,
                    ban_win_divergence=b / n - wr if p else None,
                )
            )
        rows.append(
            dict(
                season_id=season,
                label=batch[0]["league"],
                match_count=n,
                blue_win_rate=sum(g["y"] for g in batch) / n,
                heroes=data,
            )
        )
    return rows


def plots(summary, curve, seasons):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = REPORT / "figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
        }
    )
    colors = ["#547388", "#167c87", "#ee9041", "#6359af", "#c85568"]

    def save(name):
        plt.tight_layout()
        plt.savefig(dest / (name + ".png"), dpi=165, bbox_inches="tight")
        plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, k, title in zip(
        axes,
        ["logloss", "brier", "auc"],
        ["Log loss · lower", "Brier · lower", "AUC · higher"],
    ):
        bars = ax.bar(summary.index, summary[k], color=colors)
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
        ax.set_ylim(0, summary[k].max() * 1.15)
        ax.set_title(title)
    save("ablation")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "--", color="silver")
    for color, (name, c) in zip(colors, curve.groupby("model", sort=False)):
        ax.plot(c.pred, c.actual, "o-", label=name, color=color, ms=4)
    ax.set(
        title="Rolling validation · reliability",
        xlabel="Predicted blue win probability",
        ylabel="Observed blue win rate",
    )
    ax.legend()
    save("reliability")
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(seasons))
    p = np.array([row["blue_win_rate"] for row in seasons])
    ax.axhline(0.5, ls="--", color="silver")
    ax.plot(x, p, "o-", label="Blue", color="#2165ae")
    ax.plot(x, 1 - p, "o-", label="Red", color="#ce4556")
    ax.set_xticks(
        x, [row["season_id"] for row in seasons], rotation=60, ha="right", fontsize=8
    )
    ax.set(
        title="Win rate by competition · regular drafts",
        ylabel="Win rate",
        xlabel="League ID",
    )
    ax.legend(ncol=2)
    save("side_trend")


def export(games, heroes, timeline, results):
    summary, curve, model, train, val, base = results
    seasons = seasonal(games, heroes)
    samples = cases(train, val, model, heroes)
    print("cases", len(samples), "train", len(train), "holdout", len(val))
    meta = dict(
        trained_at=datetime.now(timezone.utc).isoformat(),
        train_window=[train[0]["date"], train[-1]["date"]],
        rank_d=D,
        decay_half_life_days=HALF_LIFE,
        is_demo=False,
    )
    metrics = dict(
        m0_logloss=summary.loc["M0", "logloss"],
        m1_logloss=summary.loc["M1", "logloss"],
        m2a_logloss=summary.loc["M2a", "logloss"],
        brier_score=summary.loc["M2a", "brier"],
        auc=summary.loc["M2a", "auc"],
        baseline_blue_win_rate=base,
    )
    from src.models.fm import Model

    m1 = Model(heroes, 1).fit(train)
    params = model.params()
    params["m1_model"] = dict(
        beta_0=m1.theta[0],
        beta_elo=m1.theta[1],
        hero_w=dict(zip(m1.ids, m1.theta[2:].tolist())),
    )
    files = dict(
        heroes_meta=dict(heroes=list(heroes.values())),
        model_weights=dict(meta=meta, eval=metrics, params=params),
        meta_by_season=dict(seasons=seasons),
        pairwise_lookup=dict(by_hero=Pairs().fit(train).lookup(model)),
        team_elo_timeline=dict(teams=timeline),
        blunder_cases=dict(cases=samples),
    )
    WEB.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (WEB / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf8",
        )
    plots(summary, curve, seasons)
