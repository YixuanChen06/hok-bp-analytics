import json
import numpy as np
import pandas as pd
import pytest
from src.ingame.validate_milestones import STATS, validate
from src.ingame.dynamic_wp import build, folds, predict, events
from src.ingame.extract_hud_ocr import KEYS, clean, parse, preview, usable
from src.config import WEB


def fixture():
    rows = []
    for i in range(20):
        for j, (t, event) in enumerate(
            [(0, "start"), (240, "pre_decision"), (360, "post_decision")]
        ):
            r = dict(
                match_id=str(i),
                series_id=str(i // 2),
                match_date="2026-01-01",
                tournament="fixture",
                outcome_y_blue=i % 2,
                is_verified=1,
                t_sec=t,
                event_type=event,
                decision_id="1" if j else "",
                decision_side="red" if j else "",
                decision_action="trade_tower" if j else "",
                **dict.fromkeys(STATS, 0)
            )
            r["blue_gold"] = 100 * j * (1 + i % 2)
            rows.append(r)
    d = pd.DataFrame(rows)
    ref = (
        d.drop_duplicates("match_id")
        .set_index("match_id")
        .assign(prior=0.2, duration_sec=980)
    )
    return d, ref


def test_checks():
    d, ref = fixture()
    for col, val in [
        ("t_sec", 120),
        ("blue_alive", 6),
        ("red_towers", 10),
        ("outcome_y_blue", 1),
        ("series_id", "bad"),
        ("decision_id", "2"),
    ]:
        broken = d.copy()
        broken.loc[2, col] = val
        with pytest.raises(ValueError):
            validate(broken, ref)


def test_group_and_gate():
    d = validate(*fixture())
    for tr, va in folds(d):
        assert set(d.series_id.iloc[tr]).isdisjoint(d.series_id.iloc[va])
    assert build(d.iloc[:-3])["meta"]["is_demo"]
    result = build(d)
    json.dumps(result, allow_nan=False)
    assert len(result["wpa_events"]) == 20
    assert result["decision_stratified_table"][0]["n"] == 20
    assert result["gamma_decay"][0]["gamma"] == 1


def test_symmetry():
    d = validate(*fixture())
    coeff = np.array([0.5, 1, 0.2, 0.1, 0.3])
    d["fused"] = predict(d, coeff)
    e = events(d)[0]
    assert e["wpa"] == pytest.approx(e["pre"] - e["post"])
    assert e["gold_after"] == -100
    d["decision_side"] = "blue"
    assert events(d)[0]["wpa"] == pytest.approx(-e["wpa"])
    d.prior *= -1
    d.blue_gold, d.red_gold = d.red_gold.copy(), d.blue_gold.copy()
    np.testing.assert_allclose(predict(d, coeff), 1 - d.fused)


def test_ocr():
    rows = [
        dict(dict.fromkeys(KEYS, 0), t_sec=t, blue_gold=g, blue_kills=k)
        for t, g, k in [
            (10, 100, 1),
            (10, 101, 1),
            (9, 100, 1),
            (20, 7000, 1),
            (30, 200, 0),
            (40, 300, 2),
        ]
    ]
    assert [r["outlier"] for r in clean(rows)] == [False, True, True, False]
    assert parse("time", "04:10") == 250 and parse("blue_gold", "10.1k") == 10100


def test_roi():
    pytest.importorskip("cv2")
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    assert not usable(frame)
    frame[:, ::2] = 255
    assert usable(frame)
    assert preview(frame, {"time": [0.1, 0.1, 0.3, 0.3]})[10, 20].tolist() == [
        0,
        0,
        255,
    ]


def test_ban():
    d = json.loads((WEB / "ban_and_residual.json").read_text())
    for a in d["ban_examples"]:
        for k in ["M1", "M2a"]:
            for h in a[k]:
                assert h["id"] not in a["prior"] + a["locked"]
                assert h["value"] == pytest.approx(h["gain"] * h["affinity"])
