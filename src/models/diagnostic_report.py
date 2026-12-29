"""Out-of-time diagnostics. Does not replace live M2a or the original OOF files."""

from collections import Counter, defaultdict
from itertools import groupby
from datetime import date
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from src.config import REPORT, WEB, SIDES, SCALE
from src.models.ablation import splits, tree_data
from src.models.fm import Model
from src.models.diagnose_ablation import metrics
from src.ingest.normalize import ROLES
from src.simulation.what_if import candidates


def save(key, rows):
    f = pd.DataFrame(rows)
    f.to_csv(REPORT / (key + ".csv"), index=False)
    print(key, f.to_string(index=False), sep="\n", flush=True)
    return rows


def wilson(w, n):
    z = 1.959963984540054
    p = w / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    delta = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(n=n, wins=w, wr=p, low=center - delta, high=center + delta)


def calibration(games, heroes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y0 = []
    z0 = []
    results = []
    rows = []
    for tr, va in splits(games):
        z = Model(heroes).fit(tr).logits(va)
        y = np.array([g["y"] for g in va])
        if y0:
            x = np.asarray(z0)
            labels = np.asarray(y0)
            lr = LogisticRegression().fit(x[:, None], labels)
            a, b = lr.coef_[0, 0], lr.intercept_[0]

            def objective(log_temp):
                s = x / np.exp(log_temp)
                return np.mean(np.logaddexp(0, s) - labels * s)

            T = np.exp(minimize_scalar(objective, method="bounded", bounds=(-5, 5)).x)
            probs = {
                "raw": expit(z),
                "Platt": expit(a * z + b),
                "temperature": expit(z / T),
            }
            losses = {k: metrics(y, p)["logloss"] for k, p in probs.items()}
            rows.append(
                dict(
                    season=va[0]["league"],
                    n_cal=len(labels),
                    n_test=len(y),
                    a=a,
                    b=b,
                    T=T,
                    cal_blue=labels.mean(),
                    test_blue=y.mean(),
                    diff_pp=100 * (y.mean() - labels.mean()),
                    raw_mean=probs["raw"].mean(),
                    platt_mean=probs["Platt"].mean(),
                    slope_only=metrics(y, expit(a * z))["logloss"],
                    intercept_only=metrics(y, expit(z + b))["logloss"],
                    **losses,
                    extra_loss=(losses["Platt"] - losses["raw"]) * len(y),
                )
            )
            results.append(
                pd.DataFrame(dict(y=y, **probs), index=[g["battle_id"] for g in va])
            )
        y0.extend(y)
        z0.extend(z)
    df = pd.concat(results)
    ref = pd.read_csv(REPORT / "oof.csv", index_col="battle_id").loc[df.index]
    np.testing.assert_allclose(
        df[["raw", "Platt"]], ref[["M2a", "M3"]], atol=1e-7, rtol=0
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], ls="--", color="#93a2af")
    scores = {}
    for name, col in zip(probs, ["#2369bc", "#d46825", "#008670"]):
        groups = df.groupby(np.minimum(9, (df[name] * 10).astype(int)))
        agg = groups[[name, "y"]].mean()
        scores[name] = dict(
            **metrics(df.y, df[name]),
            ece=np.average(abs(agg[name] - agg.y), weights=groups.size()),
        )
        ax.plot(
            agg[name],
            agg.y,
            "o-",
            label=f"{name}   LL {scores[name]['logloss']:.6f}",
            color=col,
        )
    ax.set(
        title=f"Forward calibration on M2a  |  {len(df):,} games · 10 equal-width bins",
        xlabel="Mean predicted blue win probability",
        ylabel="Observed blue win rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "figures/calibration_diagnosis.png", dpi=165)
    plt.close(fig)
    print(scores)
    print("Platt minus raw", scores["Platt"]["logloss"] - scores["raw"]["logloss"])
    print("Spring loss delta", rows[0]["Platt"] - rows[0]["raw"])
    print(
        "Other windows pooled delta",
        sum(r["extra_loss"] for r in rows[1:]) / sum(r["n_test"] for r in rows[1:]),
    )
    return dict(windows=save("platt_windows", rows), scores=scores)


def sides(games, heroes):
    rows = []
    past = []
    for season, group in groupby(games, key=lambda g: g["season"]):
        cur = list(group)
        prior = expit(Model(heroes).fit(past).theta[0]) if past else None
        # In-season descriptive intercept. Use only games of this competition.
        local = Model(heroes, 1).fit(cur)
        rows.append(
            dict(
                season=cur[0]["league"],
                **wilson(sum(g["y"] for g in cur), len(cur)),
                prior=prior,
                elo_diff=np.mean([g["diff"] for g in cur]),
                local_M1=expit(local.theta[0]),
            )
        )
        past.extend(cur)
    return save("season_diagnosis", rows)


def hero_stats(games, heroes, params):
    tr, va = next((t, v) for t, v in splits(games, 4) if v[0]["season"] == "20260003")
    m1 = Model(heroes, 1).fit(tr)
    fm = Model(heroes, **params).fit(tr)
    picks = defaultdict(list)
    bans = Counter()
    for g in va:
        bans.update(a["id"] for a in g["draft"] if a["action"] == "ban")
        for s in SIDES:
            for h in g["picks"][s]:
                picks[h].append(
                    (int(g["winner_side"] == s), g["diff"] * (1 if s == "blue" else -1))
                )
    rows = []
    for h, v in picks.items():
        n = len(v)
        w = sum(x[0] for x in v)
        if n < 30 or 2 * w >= n:
            continue
        i = fm.idx[h]
        rows.append(
            dict(
                hero=heroes[h]["name"],
                **wilson(w, n),
                elo_diff=np.mean([x[1] for x in v]),
                ban=bans[h] / len(va),
                pick=n / len(va),
                heat=(bans[h] + n) / len(va),
                M1_pp=100 * (expit(m1.theta[2 + i]) - 0.5),
                M2_pp=100 * (expit(fm.w[i]) - 0.5),
            )
        )
    return save("summer_heroes", sorted(rows, key=lambda x: -x["ban"])[:10])


def m2b(games, heroes):
    try:
        from lightgbm import LGBMClassifier
    except (ImportError, OSError):
        print("M2b skipped: LightGBM unavailable")
        return None
    ys = []
    ps = []
    for tr, va in splits(games, 4):
        X, V = tree_data(tr, va, heroes)

        def augment(matrix, records):
            half = (matrix.shape[1] - 1) // 2
            diff = matrix[:, 1 : 1 + half] - matrix[:, 1 + half :]
            exhausted = [[len(g["locked"][s]) for s in SIDES] for g in records]
            return np.column_stack([matrix, diff, exhausted])

        tree = LGBMClassifier(
            n_jobs=2, device_type="cpu", random_state=17, verbosity=-1
        )
        tree.fit(augment(X, tr), [g["y"] for g in tr])
        ps.extend(tree.predict_proba(augment(V, va))[:, 1])
        ys.extend(g["y"] for g in va)
    return metrics(np.array(ys), np.array(ps))


def comparison(games, heroes, grid):
    oof = pd.read_csv(REPORT / "oof.csv")
    scores = {k: metrics(oof.y, oof[k]) for k in ("M0", "M1", "M2a", "M3")}
    settings = {}
    for label, options in [("M1-grid", grid["linear"])] + [
        (
            "M2-" + k,
            [r for r in grid["interactions"] if r["params"]["interaction"] == k],
        )
        for k in ("syn", "cnt", "full")
    ]:
        best = min(
            (x for x in options if "selection" in x),
            key=lambda x: x["selection"]["logloss"],
        )
        settings[label] = best["params"]
        scores[label] = best["test"]
    tree = m2b(games, heroes)
    if tree:
        scores["M2b"] = tree
    table = save(
        "ablation_summary",
        [
            dict(
                model=k,
                **v,
                delta_M0=v["logloss"] - scores["M0"]["logloss"],
                delta_M1=v["logloss"] - scores["M1"]["logloss"],
                **settings.get(k, {}),
            )
            for k, v in scores.items()
        ],
    )
    print("settings", settings)
    print("test-only minima, never used for model selection")
    for k in ("syn", "cnt", "full"):
        rows = [
            r
            for r in grid["interactions"]
            if r["params"]["interaction"] == k and "test" in r
        ]
        oracle = min(rows, key=lambda x: x["test"]["logloss"])
        print(k, oracle["params"], oracle["test"])
    print(
        "M2-full vs M1-grid",
        scores["M2-full"]["logloss"] - scores["M1-grid"]["logloss"],
    )
    print("equal l2_w=22, d=6, latent L2=20")
    for x in grid["interactions"]:
        if tuple(x["params"][k] for k in ("l2_w", "d", "l2_latent")) == (22, 6, 20):
            print(x["params"]["interaction"], x["test"])
    return table, settings


def role_audit(tr, heroes, players):
    # Secondary candidates must be supported before the final holdout.
    import csv
    from src.config import META

    all_counts = defaultdict(Counter)
    recent = defaultdict(Counter)
    for g in tr:
        for side, h, _, lane in players[g["battle_id"]]["players"]:
            if lane not in ROLES:
                continue
            all_counts[h][ROLES[lane]] += 1
            if g["date"][:4] == "2026":
                recent[h][ROLES[lane]] += 1
    records = []
    for h in heroes.values():
        name = h["name"]
        c = all_counts[name]
        r = recent[name]
        for k, n in c.most_common():
            if (
                k != h["primary_role"]
                and k not in h["secondary_roles"]
                and (
                    n >= sum(c.values()) * 0.15
                    or (r[k] >= 15 and r[k] >= 0.20 * sum(r.values()))
                )
            ):
                h["secondary_roles"].append(k)
            records.append(
                dict(
                    hero=name,
                    lane=k,
                    n=n,
                    rate=n / sum(c.values()),
                    recent_n=r[k],
                    recent_total=sum(r.values()),
                    primary=k == h["primary_role"],
                    secondary=k in h["secondary_roles"],
                )
            )
    pd.DataFrame(records).to_csv(REPORT / "historical_roles.csv", index=False)
    print("pig roles", [r for r in records if r["hero"] == "猪八戒"])
    print("flex heroes", sum(bool(h["secondary_roles"]) for h in heroes.values()))
    with META.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(next(iter(heroes.values()))))
        out.writeheader()
        for h in heroes.values():
            out.writerow(
                {k: "|".join(v) if isinstance(v, list) else v for k, v in h.items()}
            )
    (WEB / "heroes_meta.json").write_text(
        json.dumps(dict(heroes=list(heroes.values())), indent=2, ensure_ascii=False)
    )


def case_review(tr, va, heroes, settings):
    from src.simulation.what_if import replay

    case = next(g for g in va if g["battle_id"] == "1054884368_27_1792145373")
    pig = next(g for g in va if g["battle_id"] == "1054884368_44_1792325736")
    cutoff = date.fromisoformat(tr[-1]["date"])
    pool = {
        h: heroes[h]
        for g in tr
        if (cutoff - date.fromisoformat(g["date"])).days <= 180
        for s in SIDES
        for h in g["picks"][s]
    }
    old = Model(heroes).fit(tr)
    pig_rows = []
    for flex, role in [(False, "top"), (True, "top"), (True, "jungle")]:
        out = {}
        replay(
            pig,
            old,
            heroes,
            pool,
            allow_secondary=flex,
            target_roles={18: role},
            comparisons=out,
        )
        for p, h in out[18]["top"]:
            pig_rows.append(
                dict(
                    flex=flex,
                    role=role,
                    hero=heroes[h]["name"],
                    pred=p,
                    actual=out[18]["actual"],
                    gain_pp=100 * (p - out[18]["actual"]),
                )
            )
    save("pig_check", pig_rows)
    before = {
        s: [
            x["id"]
            for x in case["draft"][:16]
            if x["action"] == "pick" and x["side"] == s
        ]
        for s in SIDES
    }
    mids = ["142", "179", "127", "152"]
    counts = Counter()
    for g in tr:
        for s, o in (SIDES, SIDES[::-1]):
            own, opp = g["picks"][s], g["picks"][o]
            counts.update(own)
            for h in set(mids) & set(own):
                for k in set(before["red"]) & set(own):
                    counts[h, k] += 1
                for k in set(before["blue"]) & set(opp):
                    counts[h, k] += 1
    names = lambda h: heroes[h]["name"]
    records = [
        dict(
            hero=names(h),
            n=counts[h],
            **{
                ("with_" if s == "red" else "vs_") + names(k): counts[h, k]
                for s in SIDES
                for k in before[s]
            },
        )
        for h in mids
    ]
    save("case_counts", records)
    totals = {names(h): counts[h] for s in SIDES for h in before[s]}
    print("case others", totals)
    sample = [
        dict(
            diff=case["diff"], picks=dict(blue=before["blue"], red=before["red"] + [h])
        )
        for h in mids
    ]
    rows = []
    intervals = []
    draws = []
    _, idx = np.unique([g["match_id"] for g in tr], return_inverse=True)
    n = int(idx.max() + 1)
    base = Model(heroes)
    X = base.design(tr)
    V = base.design(sample)
    for label, config in [
        ("M1", dict(level=1)),
        ("M2a-original", {}),
        ("M2-full", settings["M2-full"]),
    ]:
        model = Model(heroes, **config).fit(tr, prepared=X)
        ps = expit(-model.logits(sample))
        print(
            label,
            "PP vs empty slot",
            100
            * (ps - expit(-model.logits([dict(diff=case["diff"], picks=before)]))[0]),
        )
        if model.level == 2:
            print(
                "latent norms",
                np.linalg.norm(model.within),
                np.linalg.norm(model.against),
            )
        for h, p in zip(mids, ps):
            rows.append(
                dict(model=label, hero=names(h), prob=p, gain_pp=100 * (p - ps[0]))
            )
        if label == "M2a-original":
            ref = next(
                c
                for c in json.loads((WEB / "blunder_cases.json").read_text())["cases"]
                if c["case_id"] == case["battle_id"]
            )["blunder_summary"]
            np.testing.assert_allclose(
                ps,
                [ref["actual_win_prob"]]
                + [a["predicted_win_prob"] for a in ref["alternatives"]],
                atol=1e-7,
            )
        rng = np.random.default_rng(42)
        gaps = []
        for rep in range(200):
            freq = np.bincount(rng.integers(n, size=n), minlength=n)[idx]
            m = Model(heroes, **config).fit(tr, prepared=X, frequency=freq)
            v = expit(-m.compute(m.theta, V))
            gaps.append(100 * (v[1] - v[0]))
            draws.append(dict(model=label, rep=rep, gain_pp=gaps[-1]))
        lo, hi = np.quantile(gaps, [0.025, 0.975])
        intervals.append(
            dict(model=label, series=n, reps=len(gaps), seed=42, low_pp=lo, high_pp=hi)
        )
    pd.DataFrame(draws).to_csv(REPORT / "case_bootstrap_draws.csv", index=False)
    return dict(
        choices=save("case_predictions", rows),
        intervals=save("case_intervals", intervals),
        counts=records,
        others=totals,
        pig=pig_rows,
    )


def run(games, heroes, players, grid):
    table, settings = comparison(games, heroes, grid)
    cal = calibration(games, heroes)
    season = sides(games, heroes)
    hero = hero_stats(games, heroes, settings["M2-full"])
    tr, va = list(splits(games, 4))[-1]
    role_audit(tr, heroes, players)
    cases = case_review(tr, va, heroes, settings)
    best = min(row["logloss"] for row in table if row["model"].startswith("M2-"))
    original = next(x["logloss"] for x in table if x["model"] == "M1")
    excluded = sum("failed_folds" in x for x in grid["interactions"])
    print("summer CIs covering .5", sum(h["low"] <= 0.5 <= h["high"] for h in hero))
    print(
        "grid",
        len(grid["interactions"]),
        "excluded",
        excluded,
        "best interaction minus M1",
        best - original,
    )
    report = dict(
        folds=grid["folds"],
        selection="min pooled logloss on first 3 folds; evaluate on last 4",
        metrics=table,
        M2b=(
            "run"
            if any(x["model"] == "M2b" for x in table)
            else "skipped: LightGBM unavailable"
        ),
        best_interaction_minus_M1=best - original,
        beats_M1=best < original,
        excluded=excluded,
        calibration=cal,
        seasons=season,
        heroes=hero,
        cases=cases,
    )
    (REPORT / "ablation_diagnosis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    )
