import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from src.config import SCALE
from src.analytics.stats import evaluate
from src.models.fm import Model


def diagnose(folds, h, oof):
    windows = []
    preds = {d: [] for d in [365, 30, 60, 90, 180]}
    for tr, v in folds:
        m, results = predict_window(tr, v, h, preds)
        b, e = m.theta[:2]
        f = oof.loc[[g["battle_id"] for g in v]]
        test = m.logits(v) - b
        np.testing.assert_allclose(expit(test + b), f.M1, atol=1e-9)
        for g in v:
            g["bp_delta"] = oof.at[g["battle_id"], "M1"] - expit(
                b + e * g["diff"] / SCALE
            )
        scores = {}
        for d, arr in preds.items():
            a, p = results[d]
            arr.extend(p)
            scores[d] = dict(
                beta=a,
                prior=expit(a),
                predicted=p.mean(),
                **evaluate(f.y, p, f.match_id, f.M1.to_numpy())
            )
        windows.append(dict(season=v[0]["league"], actual=f.y.mean(), scores=scores))
    return dict(
        windows=windows,
        overall={
            d: evaluate(oof.y, p, oof.match_id, oof.M1.to_numpy())
            for d, p in preds.items()
        },
    )


def predict_window(tr, v, h, grid):
    m = Model(h, 1).fit(tr)
    b, e = m.theta[:2]
    base = m.logits(tr) - b
    dates = np.array([g["date"] for g in tr], dtype="datetime64[D]")
    y = np.array([g["y"] for g in tr])
    test = m.logits(v) - b
    results = {}
    for d in grid:
        w = np.exp2(-(dates.max() - dates).astype(float) / d)
        a = b if d == 365 else brentq(lambda t: w @ (expit(base + t) - y), -50, 50)
        p = expit(test + a)
        results[d] = (a, p)
    return m, results
