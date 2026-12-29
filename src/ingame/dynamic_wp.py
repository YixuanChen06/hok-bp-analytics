"""Frozen OOF prior, constrained monotone decay, grouped evaluation."""

import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from src.config import WEB
from src.analytics.stats import draws, interval, evaluate
from src.ingame.validate_milestones import load


def design(d, fusion=True):
    tau = np.minimum(d.t_sec.to_numpy() / 1200, 1)
    prior = d.prior.to_numpy()
    x = np.column_stack(
        [
            (d["blue_" + k] - d["red_" + k]) / scale
            for k, scale in zip(["gold", "towers", "dragons", "alive"], [3000, 3, 2, 2])
        ]
    )
    x[tau == 0] = 0
    if fusion:
        return prior * (1 - tau), np.column_stack([prior * tau, x])
    return np.zeros(len(d)), x


def fit(d, fusion=True):
    offset, x = design(d, fusion)
    y = d.outcome_y_blue.to_numpy()
    w = 1 / d.groupby("match_id").match_id.transform("size").to_numpy()
    w /= w.mean()

    def objective(b):
        z = offset + x @ b
        return (
            w @ (np.logaddexp(0, z) - y * z) + 5 * b @ b,
            x.T @ (w * (expit(z) - y)) + 10 * b,
        )

    bounds = [(0, 1)] + [(None, None)] * 4 if fusion else None
    r = minimize(
        objective, np.zeros(x.shape[1]), jac=True, bounds=bounds, method="L-BFGS-B"
    )
    if not r.success:
        raise RuntimeError(r.message)
    return r.x


def predict(d, b):
    offset, x = design(d, len(b) == 5)
    return expit(offset + x @ b)


def folds(d):
    return GroupKFold(5).split(d, groups=d.series_id)


def events(d):
    out = []
    for (mid, key), g in d[d.decision_id != ""].groupby(["match_id", "decision_id"]):
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        sign = 1 if a.decision_side == "blue" else -1
        gold = int(sign * (a.blue_gold - a.red_gold))
        later = d[(d.match_id == mid) & (d.t_sec == a.t_sec + 120)]
        change = (
            int(sign * (later.blue_gold.iloc[0] - later.red_gold.iloc[0]) - gold)
            if len(later)
            else None
        )
        out.append(
            dict(
                match_id=mid,
                series_id=a.series_id,
                id=key,
                side=a.decision_side,
                action=a.decision_action,
                t=int(a.t_sec),
                end=int(b.t_sec),
                gold=gold,
                bucket=["<-3k", "-3~-1k", "±1k", "1~3k", ">3k"][
                    sum([gold >= -3000, gold >= -1000, gold > 1000, gold > 3000])
                ],
                alive=int(sign * (a.blue_alive - a.red_alive)),
                pre=a.fused,
                post=b.fused,
                wpa=sign * (b.fused - a.fused),
                gold_after=change,
            )
        )
    return out


def summary(x):
    x = x.dropna()
    n = len(x)
    if not n:
        return dict(n=0, low_sample=True)
    samples = [(x.values[i].mean(), np.median(x.values[i])) for i in draws(x.index)]
    return dict(
        n=n,
        low_sample=n < 10,
        mean=x.mean(),
        median=x.median(),
        ci=interval(np.array(samples)[:, 0]),
        median_ci=interval(np.array(samples)[:, 1]),
    )


def strata(items):
    if not items:
        return [], []
    d = pd.DataFrame(items).set_index("series_id")
    rows = []
    for (bucket, alive, action), g in d.groupby(["bucket", "alive", "action"]):
        rows.append(
            dict(
                bucket=bucket,
                alive=int(alive),
                action=action,
                n=len(g),
                low_sample=len(g) < 10,
                wpa=summary(g.wpa),
                gold_after=summary(g.gold_after),
            )
        )
    ipw = []
    if len(d) >= 80 and d.action.nunique() > 1:
        x = np.column_stack([d.gold / 3000, d.alive, d.t / 1200])
        model = LogisticRegression().fit(x, d.action)
        p = model.predict_proba(x)
        for j, k in enumerate(model.classes_):
            mask = (d.action == k).values
            w = 1 / p[mask, j].clip(0.05)
            y = d.wpa.values[mask]
            ipw.append(
                dict(
                    action=k,
                    n=len(y),
                    mean=np.average(y, weights=w),
                    ci=interval(
                        [np.average(y[i], weights=w[i]) for i in draws(d.index[mask])]
                    ),
                )
            )
    return rows, ipw


def build(data):
    d = data[(data.is_verified == 1) & (data.event_type != "end")].copy()
    # Require a verified start and a non-trivial observation for a game to count.
    ok = set(d.loc[d.t_sec > 0, "match_id"]) & set(
        d.loc[d.event_type == "start", "match_id"]
    )
    d = d[d.match_id.isin(ok)].reset_index(drop=True)
    demo = len(ok) < 20 or d.series_id.nunique() < 5 or d.outcome_y_blue.nunique() < 2
    result = dict(
        meta=dict(
            is_demo=demo,
            games=len(ok),
            series=d.series_id.nunique(),
            nodes=len(d),
            minimum=20,
            method="GroupKFold 5 / OOF M1",
        ),
        model_eval_by_bucket=[],
        gamma_decay=[],
        wpa_events=[],
        decision_stratified_table=[],
        ipw=[],
    )
    if demo:
        return result
    d["M1"] = expit(d.prior)
    for tr, va in folds(d):
        for key in ["state", "fused"]:
            d.loc[va, key] = predict(d.iloc[va], fit(d.iloc[tr], key == "fused"))
    for label, g in d.groupby(
        pd.cut(
            d.t_sec,
            [0, 240, 600, 900, 1200, np.inf],
            labels=["0–4", "4–10", "10–15", "15–20", "20+"],
            right=False,
        ),
        observed=True,
    ):
        result["model_eval_by_bucket"].append(
            dict(
                bucket=label,
                n=len(g),
                games=g.match_id.nunique(),
                low_sample=g.match_id.nunique() < 10,
                **{
                    k: evaluate(g.outcome_y_blue, g[k], g.series_id, g.M1.to_numpy())
                    for k in ["M1", "state", "fused"]
                }
            )
        )
    result["wpa_events"] = events(d)
    result["decision_stratified_table"], result["ipw"] = strata(result["wpa_events"])
    b = fit(d)
    result["coefficients"] = b.tolist()
    # Give each sampled copy of a series its own identity for game weights.
    boot = []
    groups = [g for _, g in d.groupby("series_id")]
    for ids in np.random.default_rng(42).integers(len(groups), size=(200, len(groups))):
        copies = [
            groups[i].assign(match_id=groups[i].match_id + "#" + str(j))
            for j, i in enumerate(ids)
        ]
        boot.append(fit(pd.concat(copies, ignore_index=True))[0])
    boot = np.array(boot)
    for t in range(26):
        tau = min(t / 20, 1)
        result["gamma_decay"].append(
            dict(
                minute=t, gamma=1 - tau + tau * b[0], ci=interval(1 - tau + tau * boot)
            )
        )
    return result


if __name__ == "__main__":
    result = build(load())
    print(result["meta"])
    (WEB / "ingame_wpa.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    )
