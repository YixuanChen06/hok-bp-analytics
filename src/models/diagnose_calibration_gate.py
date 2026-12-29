"""All transforms trained on preceding competitions' out-of-fold logits."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from src.analytics.stats import evaluate
from src.models.fm import Model


def scaled(z, y, test, temp):
    def objective(t):
        a, b = t
        v = a * z + b
        return (np.logaddexp(0, v) - y * v).sum() + 10 * ((a - 1) ** 2 + b * b)

    result = minimize(
        objective, [1.0, 0.0], bounds=[(0.001, None), (0, 0) if temp else (None, None)]
    )
    if not result.success:
        raise RuntimeError(result.message)
    a, b = result.x
    return expit(a * test + b)


def diagnose(folds, h, oof):
    tr, val = folds[0]
    z = Model(h).fit(tr).logits(val)
    y = np.array([g["y"] for g in val])
    parts = []
    for _, v in folds[1:]:
        f = oof.loc[[g["battle_id"] for g in v]].copy()
        test = logit(f.M2a.to_numpy())
        f["history_n"] = len(y)
        for gate in (200, 300, 400):
            f[f"n{gate}"] = f.M2a if len(y) < gate else f.M3
        for temp, key in enumerate(["regularized", "temperature"]):
            f[key] = scaled(z, y, test, temp)
        parts.append(f)
        z = np.r_[z, test]
        y = np.r_[y, f.y]
    import pandas as pd

    def score(df):
        return {
            k: evaluate(df.y, df[k], df.match_id, df.M2a.to_numpy())
            for k in ["M2a", "M3", "n200", "n300", "n400", "regularized", "temperature"]
        }

    return dict(
        overall=score(pd.concat(parts)),
        later=score(pd.concat(parts[1:])),
        windows=[
            dict(
                season=str(f.season.iloc[0]),
                history_n=int(f.history_n.iloc[0]),
                scores=score(f),
            )
            for f in parts
        ],
    )
