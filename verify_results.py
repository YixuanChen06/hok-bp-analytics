"""Run from the project root after npm ci in web/ (Node 22.18+)."""

import json
import random
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.config import REPORT, ROOT, WEB
from src.export import build_web_json as export
from src.ingest.load_raw import load
from src.ingest.normalize import normalize, align_sides
from src.features.elo import rate
from src.features.context import annotate
from src.models.ablation import splits
from src.models.fm import Model
from src.simulation.what_if import replay


def read(name):
    return json.loads((WEB / (name + ".json")).read_text(encoding="utf8"))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def main():
    model = read("model_weights")
    assert not model["meta"]["is_demo"]
    seasons = read("meta_by_season")["seasons"]
    games, names, players = load()
    align_sides(games, players)
    annotate(games)
    games = [g for g in games if g["status"] == "regular"]
    teams, heroes = normalize(
        games,
        names,
        players,
        min(g["date"] for g in games if g["season"] == games[-1]["season"]),
    )
    rate(games, teams)
    assert sum(x["match_count"] for x in seasons) == len(games)
    assert export.seasonal(games, heroes) == seasons
    audit = pd.read_csv(REPORT / "audit.csv", dtype=str)
    assert set(audit.loc[audit.status == "regular", "battle_id"]) == {
        g["battle_id"] for g in games
    }
    for x in seasons:
        batch = [g for g in games if g["season"] == x["season_id"]]
        assert sum(h["games"] for h in x["heroes"]) == 10 * len(batch)
        assert sum(h["wins"] for h in x["heroes"]) == 5 * len(batch)
        close(x["blue_win_rate"], np.mean([g["winner_side"] == "blue" for g in batch]))
    oof = pd.read_csv(REPORT / "oof.csv", dtype={"season": str}).set_index(
        "battle_id", verify_integrity=True
    )
    m = pd.read_csv(REPORT / "metrics.csv")
    cal = pd.read_csv(REPORT / "calibration.csv")
    stats = m[m.window == "overall"].set_index("model")
    curve = cal[cal.window == "overall"]
    for row in m.itertuples():
        part = oof if row.window == "overall" else oof[oof.season == row.window]
        p, y = part[row.model], part.y
        assert len(p) == row.n and p.between(0, 1).all()
        close(
            [
                -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean(),
                ((p - y) ** 2).mean(),
                roc_auc_score(y, p),
            ],
            [row.logloss, row.brier, row.auc],
        )
        bins = cal[(cal.window == row.window) & (cal.model == row.model)]
        assert bins.n.sum() == len(p)
        for r in bins.itertuples():
            mask = np.minimum((p * 10).astype(int), 9) == r.bin
            close([mask.sum(), p[mask].mean(), y[mask].mean()], [r.n, r.pred, r.actual])
    ev = model["eval"]
    close(
        [
            ev[k]
            for k in (
                "m0_logloss",
                "m1_logloss",
                "m2a_logloss",
                "brier_score",
                "auc",
                "baseline_blue_win_rate",
            )
        ],
        [
            *stats.loc[["M0", "M1", "M2a"], "logloss"],
            stats.loc["M2a", "brier"],
            stats.loc["M2a", "auc"],
            oof.y.mean(),
        ],
    )
    # Draw into a temporary directory. Never replace the reference figures.
    with tempfile.TemporaryDirectory() as tmp, patch.object(
        export, "REPORT", Path(tmp)
    ):
        export.plots(stats, curve, seasons)
        for name in ("ablation", "reliability", "side_trend"):
            rel = Path("figures") / (name + ".png")
            with Image.open(REPORT / rel) as saved, Image.open(Path(tmp) / rel) as new:
                np.testing.assert_array_equal(np.array(saved), np.array(new))
            print(name, "pixel match")
    seed = 42
    sample = random.Random(seed).sample(list(oof.index), 3)
    assert oof.loc[sample].match_id.nunique() == 3
    checks = []
    priors = []
    covered = set()
    for train, val in splits(games, 4):
        fm = Model(heroes).fit(train)
        ids = [g["battle_id"] for g in val]
        covered.update(ids)
        assert all(oof.at[g["battle_id"], "y"] == g["y"] for g in val)
        np.testing.assert_allclose(
            expit(fm.logits(val)), oof.loc[ids, "M2a"], atol=1e-6, rtol=0
        )
        priors.append(
            dict(
                competition=val[0]["league"],
                train_end=train[-1]["date"],
                n=len(val),
                observed=oof.loc[ids, "y"].mean(),
                intercept=fm.theta[0],
                prior=expit(fm.theta[0]),
            )
        )
        params = (
            model["params"]
            if val[-1]["season"] == seasons[-1]["season_id"]
            else fm.params()
        )
        for g in val:
            if g["battle_id"] not in sample:
                continue
            trace = {}
            replay(g, fm, heroes, heroes, trace=trace)
            payload = dict(
                params=params,
                picks=g["picks"],
                blueElo=g["elo_blue"],
                redElo=g["elo_red"],
                pure=False,
            )
            code = """import {infer} from './web/src/lib/inference.ts';
            import {readFileSync} from 'node:fs';
            console.log(JSON.stringify(infer(JSON.parse(readFileSync(0,'utf8')))))"""
            ts = json.loads(
                subprocess.run(
                    [
                        "node",
                        "--experimental-strip-types",
                        "--input-type=module",
                        "-e",
                        code,
                    ],
                    cwd=ROOT,
                    input=json.dumps(payload),
                    text=True,
                    capture_output=True,
                    check=True,
                ).stdout
            )
            assert (
                len(trace) == 6
                and abs(trace["win_prob"] - oof.at[g["battle_id"], "M2a"]) < 1e-6
            )
            for k, v in trace.items():
                err = abs(v - ts[k])
                assert err < 1e-4
                checks.append(
                    dict(
                        seed=seed,
                        match_id=g["match_id"],
                        battle_id=g["battle_id"],
                        game_no=g["game_no"],
                        blue=g["blue"]["team"],
                        red=g["red"]["team"],
                        train_end=train[-1]["date"],
                        term=k,
                        python=v,
                        typescript=ts[k],
                        abs_error=err,
                    )
                )
    assert covered == set(oof.index) and len(checks) == 18
    pd.DataFrame(checks).to_csv(REPORT / "cross_check.csv", index=False)
    pd.DataFrame(priors).to_csv(REPORT / "side_priors.csv", index=False)
    print(pd.DataFrame(priors).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))
    print(
        "regular, OOF, max error:",
        len(games),
        len(oof),
        max(x["abs_error"] for x in checks),
    )
    print(
        "improvements",
        stats.loc["M0", ["logloss", "brier"]] - stats[["logloss", "brier"]],
    )
    for k, group in curve.groupby("model"):
        print(k, "ECE", np.average(abs(group.pred - group.actual), weights=group.n))
    # Validate candidates and their actual in-game lane separately.
    from src.simulation.what_if import cases
    from src.ingest.normalize import ROLES

    saved = read("blunder_cases")["cases"]
    recomputed = cases(train, val, fm, heroes)
    assert len(saved) == len(recomputed)
    audits = []
    for c, d in zip(saved, recomputed):
        assert c["case_id"] == d["case_id"]
        a, b = c["blunder_summary"], d["blunder_summary"]
        assert a["step_idx"] == b["step_idx"]
        step = c["steps"][a["step_idx"] - 1]
        assert step["hero_id"] == a["actual_hero_id"] and step["is_blunder"]
        assert len(a["alternatives"]) == 3
        for x, z in zip(a["alternatives"], b["alternatives"]):
            assert x["hero_id"] == z["hero_id"]
            np.testing.assert_allclose(x["gain_pp"], z["gain_pp"], atol=1e-4, rtol=0)
        name = heroes[step["hero_id"]]["name"]
        lane = next(
            l
            for side, h, _, l in players[c["case_id"]]["players"]
            if side == step["side"] and h == name
        )
        audits.append(
            dict(
                case_id=c["case_id"],
                step=a["step_idx"],
                hero=name,
                primary_role=step["role"],
                played_lane=lane,
                matched=ROLES.get(lane) == step["role"],
            )
        )
    pd.DataFrame(audits).to_csv(REPORT / "case_roles.csv", index=False)
    print("role matches", sum(x["matched"] for x in audits), "/", len(audits))
    print("QC PASS")


if __name__ == "__main__":
    main()
