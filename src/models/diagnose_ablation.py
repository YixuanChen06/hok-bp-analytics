"""python -m src.models.diagnose_ablation. No production model selection on 2026 scores."""

from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed, parallel_config
from src.config import REPORT, WEB
from src.ingest.load_raw import load
from src.ingest.normalize import align_sides, normalize
from src.features.context import annotate
from src.features.elo import rate
from src.models.ablation import splits
from src.models.fm import Model


def source():
    rows, names, players = load()
    align_sides(rows, players)
    annotate(rows)
    games = [g for g in rows if g["status"] == "regular"]
    teams, heroes = normalize(
        rows,
        names,
        players,
        min(g["date"] for g in games if g["season"] == games[-1]["season"]),
    )
    rate(games, teams)
    return games, heroes, players


def metrics(y, p):
    return dict(
        logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
        brier=float(np.mean((p - y) ** 2)),
        auc=float(roc_auc_score(y, p)),
    )


def predict(ids, dates, X, V, params):
    try:
        m = Model(ids, **params).fit(dates, prepared=X)
    except RuntimeError as exc:
        print(
            "Excluded nonconverged configuration", params, len(dates), exc, flush=True
        )
        return None
    return expit(m.compute(m.theta, V))


def grid(games, heroes):
    # Three previous competitions for selection. 2026 folds are never used for tuning.
    folds = list(splits(games, 7))
    ids = list(heroes)
    base = Model(ids)
    data = []
    for tr, va in folds:
        data.append(
            (
                [dict(date=g["date"], y=g["y"]) for g in tr],
                base.design(tr),
                base.design(va),
            )
        )
    y = np.array([g["y"] for _, v in folds for g in v])
    cut = sum(len(v) for _, v in folds[:3])

    def score(params):
        batches = Parallel(n_jobs=4, verbose=5)(
            delayed(predict)(ids, *a, p) for p in params for a in data
        )
        results = []
        for j, p in enumerate(params):
            ps = batches[j * 7 : j * 7 + 7]
            if any(x is None for x in ps):
                results.append(
                    dict(
                        params=p,
                        failed_folds=[i for i, x in enumerate(ps) if x is None],
                    )
                )
                continue
            pred = np.concatenate(ps)
            results.append(
                dict(
                    params=p,
                    selection=metrics(y[:cut], pred[:cut]),
                    test=metrics(y[cut:], pred[cut:]),
                    windows=[
                        metrics(np.array([g["y"] for g in v]), pr)
                        for pr, (_, v) in zip(ps, folds)
                    ][3:],
                )
            )
        return results

    with parallel_config(backend="loky", inner_max_num_threads=1):
        linear = score(
            [
                dict(level=1, l2_w=w)
                for w in [
                    1,
                    5,
                    10,
                    20,
                    22,
                    40,
                    60,
                    80,
                    100,
                    150,
                    250,
                    500,
                    750,
                    1000,
                    1250,
                    1500,
                    2000,
                    5000,
                ]
            ]
        )
        w = min(linear, key=lambda x: x["selection"]["logloss"])["params"]["l2_w"]
        print("l2_w selected", w, flush=True)
        grid_rows = score(
            [
                dict(interaction=k, l2_w=w0, l2_latent=l, d=d)
                for w0 in sorted({22, 40, w})
                for k, d, l in product(
                    ["syn", "cnt", "full"],
                    [1, 2, 4, 6],
                    [1, 5, 10, 20, 25, 30, 50, 100],
                )
            ]
        )
    return dict(
        folds=[
            dict(train_end=t[-1]["date"], validation=v[0]["league"], n=len(v))
            for t, v in folds
        ],
        linear=linear,
        interactions=grid_rows,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-grid",
        action="store_true",
        help="Only when source, folds and model code are unchanged",
    )
    args = parser.parse_args()
    games, heroes, players = source()
    dest = REPORT / "diagnostic_grid.json"
    if not args.reuse_grid:
        dest.write_text(json.dumps(grid(games, heroes), indent=2, ensure_ascii=False))
    from src.models.diagnostic_report import run

    run(games, heroes, players, json.loads(dest.read_text()))
