from copy import deepcopy
import numpy as np
from scipy.optimize import check_grad
from src.features.elo import rate
from src.models.ablation import splits
from src.models.fm import Model
from src.simulation.what_if import candidates
from src.features.pairwise import Pairs
from src.config import ALPHA, K


def rows():
    return [
        dict(
            date=f"2025-01-{i+1:02}",
            season=str(i // 2),
            match_id=str(i),
            y=1 - j,
            blue=dict(team_id="a"),
            red=dict(team_id="b"),
            winner_side=["blue", "red"][j],
            picks=dict(blue=["1", "2"], red=["3", "4"]),
            diff=i,
        )
        for i in range(8)
        for j in (0, 1)
    ]


def test_strict_elo():
    g = rows()
    teams = {"a": {}, "b": {}}
    g[1]["y"] = 1
    rate(g, teams)
    assert g[0]["diff"] == g[1]["diff"] == 0
    assert g[2]["diff"] == 2 * K
    for current in g:
        past = deepcopy(rows())
        past[1]["y"] = 1
        for r in past:
            if r["date"] >= current["date"]:
                r["y"] = 1 - r["y"]
        rate(past, teams)
        assert [x["diff"] for x in past if x["date"] == current["date"]] == [
            current["diff"]
        ] * 2
    pair = rows()[::4]
    rate(pair, teams)
    assert np.isclose(pair[1]["diff"], K * ALPHA)


def test_series_windows():
    for train, val in splits(rows(), 3):
        assert not {g["match_id"] for g in train} & {g["match_id"] for g in val}
        assert max(g["date"] for g in train) < min(g["date"] for g in val)


def test_candidates():
    heroes = {i: dict(primary_role="top" if i < 5 else "mid") for i in range(6)}
    assert candidates(heroes, "top", [0], [1, 2], [3]) == [4]


def test_gradient_and_swap():
    model = Model("1234")
    g = rows()[:3]
    X = model.design(g)
    target = (np.array([1, 0, 1]), np.array([0.5, 0.8, 1]))
    f = lambda t: model.compute(t, X, target)
    assert check_grad(lambda t: f(t)[0], lambda t: f(t)[1], model.theta) < 1e-4
    e, b, r = X
    assert np.allclose(
        model.compute(model.theta, X),
        -model.compute(model.theta, (-e, r, b)),
        atol=1e-14,
    )


def test_training_only_pairs():
    g = rows()
    pairs = Pairs().fit(g[:1])
    assert pairs.smooth(("against", "1", "3")) == 11 / 21
    assert pairs.counts["with", "1", "2"] == [1, 1]


def test_real_windows_and_locks():
    import pytest
    from src.config import RAW
    from src.ingest.load_raw import load
    from src.ingest.normalize import align_sides
    from src.features.context import annotate

    if not list(RAW.rglob("battles.jsonl")):
        pytest.skip("run sh download.sh")
    games, _, players = load()
    align_sides(games, players)
    annotate(games)
    regular = [g for g in games if g["status"] == "regular"]
    for train, val in splits(regular):
        assert {r["match_id"] for r in train}.isdisjoint(r["match_id"] for r in val)
        assert max(r["date"] for r in train) < min(r["date"] for r in val)
    for g in regular:
        for s in ("blue", "red"):
            assert not set(g["locked"][s]).intersection(g["picks"][s])
        assert not g["blind"] and not g["suspect_forfeit"]


def test_secondary_opt_in_and_locks():
    heroes = {h: dict(primary_role="top", secondary_roles=["jungle"]) for h in "abcd"}
    assert candidates(heroes, "jungle", "a", "b", "c") == []
    assert candidates(heroes, "jungle", "a", "b", "c", allow_secondary=True) == ["d"]


def test_split_regularization_and_dropped_terms():
    from src.models.diagnostic_report import wilson

    assert wilson(13, 32)["low"] < 0.5 < wilson(13, 32)["high"]
    for k in ("syn", "cnt", "full"):
        model = Model("1234", interaction=k, d=2, l2_w=5, l2_latent=20)
        X = model.design(rows()[:3])
        target = (np.array([1, 0, 1]), np.array([0.5, 0.8, 1]))

        def objective(t):
            return model.compute(t, X, target)

        assert (
            check_grad(
                lambda t: objective(t)[0], lambda t: objective(t)[1], model.theta
            )
            < 1e-4
        )
        w, u, p, q = model.unpack(model.theta)
        if k == "syn":
            assert not (p.any() or q.any())
        if k == "cnt":
            assert not u.any()
