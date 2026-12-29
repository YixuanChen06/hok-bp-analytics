import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata


def interval(v):
    return np.quantile(v, [0.025, 0.975]).tolist() if len(v) else None


def draws(groups, n=500):
    _, i = np.unique(groups, return_inverse=True)
    ids = [np.where(i == j)[0] for j in range(i.max() + 1)]
    rng = np.random.default_rng(42)
    for row in rng.integers(len(ids), size=(n, len(ids))):
        yield np.concatenate([ids[j] for j in row])


def loss(y, p):
    z = logit(np.clip(p, 1e-12, 1 - 1e-12))
    return np.logaddexp(0, z) - y * z


def evaluate(y, p, groups, ref):
    y, p = np.asarray(y), np.asarray(p)
    ll = loss(y, p)
    a = np.stack(
        [ll, (p - y) ** 2, ll - loss(y, ref), (p - y) ** 2 - (ref - y) ** 2], 1
    )
    samples, auc = [], []
    for i in draws(groups):
        samples.append(a[i].mean(0))
        pos = y[i] == 1
        n = pos.sum()
        if 0 < n < len(i):
            auc.append(
                (rankdata(p[i])[pos].sum() - n * (n + 1) / 2) / (n * (len(i) - n))
            )
    samples = np.array(samples)
    out = dict(
        n=len(y),
        series=len(set(groups)),
        auc_ci=interval(auc),
        auc=roc_auc_score(y, p) if len(set(y)) > 1 else None,
    )
    for j, key in enumerate(["logloss", "brier", "delta_ll", "delta_brier"]):
        out[key] = a[:, j].mean()
        out[key + "_ci"] = interval(samples[:, j])
    return out
