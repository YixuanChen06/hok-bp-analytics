import ast
import csv
import json
import pytest
from src.config import REPORT, WEB


def test_real_exports():
    if not (WEB / "model_weights.json").exists():
        pytest.skip("run python run_pipeline.py")

    def read(name):
        return json.loads((WEB / (name + ".json")).read_text(encoding="utf8"))

    assert {f.stem for f in WEB.glob("*.json")} == set(
        "heroes_meta meta_by_season team_elo_timeline model_weights pairwise_lookup blunder_cases ban_and_residual ingame_wpa replay_timeline".split()
    )
    roles = {h["id"]: h["primary_role"] for h in read("heroes_meta")["heroes"]}
    with (REPORT / "audit.csv").open() as f:
        audit = {r["battle_id"]: r for r in csv.DictReader(f)}
    with (REPORT / "oof.csv").open() as f:
        probs = {r["battle_id"]: float(r["M2a"]) for r in csv.DictReader(f)}
    cases = read("blunder_cases")["cases"]
    assert 8 <= len(cases) <= 10
    for c in cases:
        row = audit[c["case_id"]]
        assert row["status"] == "regular" and row["history_ok"] == "True"
        assert c["steps"][-1]["blue_win_prob"] == pytest.approx(
            probs[c["case_id"]], abs=1e-12
        )
        summary = c["blunder_summary"]
        hand = c["steps"][summary["step_idx"] - 1]
        assert hand["is_blunder"] and hand["action"] == "pick"
        assert sum(s["is_blunder"] for s in c["steps"]) == 1
        forbidden = set(ast.literal_eval(row["locked"])[hand["side"]])
        forbidden.update(s["hero_id"] for s in c["steps"][: hand["step_idx"]])
        alts = summary["alternatives"]
        assert len({a["hero_id"] for a in alts}) == 3
        for a in alts:
            assert a["hero_id"] not in forbidden
            assert roles[a["hero_id"]] == hand["role"]
            assert a["gain_pp"] == pytest.approx(
                100 * (a["predicted_win_prob"] - summary["actual_win_prob"])
            )
    for h in read("pairwise_lookup")["by_hero"].values():
        for items in h.values():
            assert all(r["low_sample"] == (r["games"] < 15) for r in items)
