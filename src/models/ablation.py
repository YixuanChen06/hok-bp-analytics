from itertools import groupby, permutations, product
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from src.config import REPORT, SIDES
from src.features.pairwise import Pairs
from src.models.fm import Model


def splits(games, n=5):
    seen = {}
    for g in games:
        if seen.setdefault(g["match_id"], g["date"]) != g["date"]:
            raise ValueError("系列赛日期冲突")
    seasons = list(dict.fromkeys(g["season"] for g in games))
    if len(seasons) < n + 1:
        raise ValueError("历史窗口不足")
    for season in seasons[-n:]:
        val = [g for g in games if g["season"] == season]
        train = [g for g in games if g["date"] < val[0]["date"]]
        assert max(g["date"] for g in train) < min(g["date"] for g in val)
        assert not {g["match_id"] for g in train}.intersection(
            g["match_id"] for g in val
        )
        yield train, val


def tree_data(train, val, heroes):
    pairs = Pairs()
    tags = sorted({t for h in heroes.values() for t in h["tags"]})

    def features(g):
        row = [g["diff"]]
        for s, o in (SIDES, SIDES[::-1]):
            own = g["picks"][s]
            for kind, items in [
                ("with", permutations(own, 2)),
                ("against", product(own, g["picks"][o])),
            ]:
                x = [pairs.smooth((kind, h, k)) for h, k in items]
                row.extend([min(x), np.mean(x), max(x)])
            row.extend(sum(t in heroes[h]["tags"] for h in own) for t in tags)
        return row

    X = []
    for _, day in groupby(train, key=lambda g: g["date"]):
        batch = list(day)
        X.extend(map(features, batch))
        for g in batch:
            pairs.update(g)
    return np.array(X), np.array(list(map(features, val)))


def evaluate(games, heroes, smoke=False):
    try:
        from lightgbm import LGBMClassifier
    except (ImportError, OSError):
        LGBMClassifier = None
        print("M2b skipped: LightGBM unavailable")
    previous, labels, frames = [], [], []
    for train, val in splits(games, 3 if smoke else 5):
        print(
            "fold",
            len(train),
            train[-1]["date"],
            "->",
            len(val),
            val[0]["date"],
            val[-1]["date"],
            flush=True,
        )
        frame = pd.DataFrame(
            [
                {k: g[k] for k in ("date", "match_id", "battle_id", "season", "y")}
                for g in val
            ]
        )
        fm = Model(heroes).fit(train)
        z = fm.logits(val)
        if previous:
            for i in (0, 1):
                frame[f"M{i}"] = expit(Model(heroes, i).fit(train).logits(val))
            frame["M2a"] = expit(z)
            platt = LogisticRegression().fit(np.array(previous)[:, None], labels)
            frame["M3"] = platt.predict_proba(z[:, None])[:, 1]
            if LGBMClassifier:
                X, V = tree_data(train, val, heroes)
                tree = LGBMClassifier(
                    n_jobs=2, device_type="cpu", random_state=17, verbosity=-1
                )
                frame["M2b"] = tree.fit(X, [g["y"] for g in train]).predict_proba(V)[
                    :, 1
                ]
            frames.append(frame)
        previous.extend(z)
        labels.extend(frame.y)
    oof = pd.concat(frames, ignore_index=True)
    oof.to_csv(REPORT / "oof.csv", index=False)
    rows = []
    curves = []
    for season, f in [("overall", oof), *oof.groupby("season")]:
        for name in oof.columns[5:]:
            p = f[name]
            rows.append(
                dict(
                    window=season,
                    model=name,
                    n=len(f),
                    logloss=log_loss(f.y, p, labels=[0, 1]),
                    brier=brier_score_loss(f.y, p),
                    auc=roc_auc_score(f.y, p) if f.y.nunique() > 1 else None,
                )
            )
            for i, b in f.groupby(np.minimum((p * 10).astype(int), 9)):
                curves.append(
                    dict(
                        window=season,
                        model=name,
                        bin=i,
                        n=len(b),
                        pred=b[name].mean(),
                        actual=b.y.mean(),
                    )
                )
    metrics = pd.DataFrame(rows)
    curve = pd.DataFrame(curves)
    metrics.to_csv(REPORT / "metrics.csv", index=False)
    curve.to_csv(REPORT / "calibration.csv", index=False)
    summary = metrics[metrics.window == "overall"].set_index("model")
    print(summary)
    return (
        summary,
        curve[curve.window == "overall"],
        fm,
        train,
        val,
        float(oof.y.mean()),
    )
