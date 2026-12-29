import json
import pandas as pd
from src.config import WEB, REPORT, ROOT
from src.models.diagnose_ablation import source
from src.models.ablation import splits
from src.models import diagnose_calibration_gate as gate, diagnose_side_prior as side
from src.features.dynamic_roles import audit
from src.analytics.residual_and_duration import residuals, duration
from src.simulation.ban_value import examples


def main():
    games, h, players = source()
    folds = list(splits(games))
    oof = pd.read_csv(REPORT / "oof.csv", dtype={"match_id": str}).set_index(
        "battle_id"
    )
    val = [g for _, v in folds[1:] for g in v]
    assert list(oof.index) == [g["battle_id"] for g in val]
    cal = gate.diagnose(folds, h, oof)
    pri = side.diagnose(folds[1:], h, oof)
    roles = [audit(tr, h, players) for tr, v in folds[1:]]
    year = audit(val, h, players)
    res = residuals(val, oof)
    dur = duration(games, h)
    bans = examples(folds, h)
    data = dict(
        schema_version="2.0",
        calibration_gate_summary=cal,
        side_prior_summary=pri,
        team_residuals=res,
        duration_curves=dur,
        ban_examples=bans,
    )
    (REPORT / "dynamic_roles.json").write_text(
        json.dumps(dict(training=roles, year2026=year), ensure_ascii=False, indent=2)
    )
    panel = [
        dict(
            match_id=g["battle_id"],
            series_id=g["match_id"],
            tournament=g["league"],
            match_date=g["date"],
            outcome_y_blue=g["y"],
            duration_sec=g["duration_sec"],
            stage=g["stage"],
            blue=g["blue"]["team"],
            red=g["red"]["team"],
            game=g["game_no"],
        )
        for g in val
    ]
    pd.DataFrame(panel).to_csv(ROOT / "data/ingame/games.csv", index=False)
    from src.ingame.validate_milestones import FIELDS, ANCHORS

    selected = [
        g for g in panel if g["stage"] == "季后赛" and "夏季赛" in g["tournament"]
    ]
    pilot = []
    for g in (
        pd.DataFrame(selected).drop_duplicates("series_id").head(10).to_dict("records")
    ):
        for event, t in ANCHORS.items():
            if t < g["duration_sec"]:
                pilot.append(dict(**g, event_type=event, t_sec=t, is_verified=0))
    pd.DataFrame(pilot, columns=FIELDS).to_csv(
        ROOT / "data/ingame/pilot_10.csv", index=False
    )
    pig = year["heroes"]["猪八戒"]
    lines = [
        "# Sprint 1 · 冻结模型回测",
        "原始 M2a 用于校准对照，原始 M1 用于截距对照。95% 区间按系列赛配对 Bootstrap 500 次。负差代表损失下降。",
    ]
    for label, obj in [("校准", cal), ("仅重估 M1 截距", pri)]:
        lines += [
            "",
            "## " + label,
            "",
            "策略 | n | Log-Loss | Brier | AUC | ΔLL [95%]",
            "---|---:|---:|---:|---:|---:",
        ]
        for key, r in obj["overall"].items():
            l, u = r["delta_ll_ci"]
            lines.append(
                f"{key} | {r['n']} | {r['logloss']:.6f} | {r['brier']:.6f} | {r['auc']:.6f} | {r['delta_ll']:+.6f} [{l:+.6f}, {u:+.6f}]"
            )
    r = cal["later"]["n200"]
    lines += [
        "",
        f"各窗校准样本 {[w['history_n'] for w in cal['windows']]}。三档门槛仅跳过首窗。后三窗 n={r['n']}，ΔLL {r['delta_ll']:+.6f}，95% [{r['delta_ll_ci'][0]:+.6f}, {r['delta_ll_ci'][1]:+.6f}]，跨零。门槛在看过结果后提出，保留观察，不更换线上模型。正则 Platt 向 (1,0) 收缩，温度模型固定偏置为零，惩罚系数均为 10。",
        "",
        "### 等实力、中性阵容蓝方先验",
        "冻结 M1 其他参数。边际胜率与截距估计对象不同，短窗口只作诊断。",
    ]
    for w in pri["windows"]:
        lines.append(
            f"\n- {w['season']} n={w['scores'][365]['n']} 实际 {w['actual']:.2%} "
            + " / ".join(f"{d}天 {a['prior']:.2%}" for d, a in w["scores"].items())
        )
    lines += [
        "",
        "## 分路与执行",
        f"\nplayers.jsonl 的分路记录。至少 15 次且两路各占 ≥15%。2026 猪八戒 打野 {pig['counts']['jungle']}/{pig['n']}（{pig['shares']['jungle']:.2%}）。保留静态列表，训练窗明细见 [分路审计](dynamic_roles.json)。",
    ]
    for a in roles:
        lines.append(
            f"\n- 截至 {a['end']} 动态 {a['dynamic_n']}，静态 {a['static_n']}。新增 {'、'.join(a['added']) or '无'}。移出 {'、'.join(a['removed'])}。"
        )
    lines += [
        "",
        f"残差来自 {len(val)} 局 M1 OOF，收缩量 25。BP 增量以相同 Elo 和截距、英雄项置零为基准。残差含版本、选手状态和模型误差。时长覆盖 {dur['n']} 局，按预设英雄标签计数唯一领先分组，平局不分组。时长是赛后变量，Wilson 区间仅作描述。",
        "",
        "## Ban 复盘",
        f"\n共 {len(bans)} 个历史状态。只考察训练末段 90 天有选用记录的英雄，向联赛选用率收缩 25 局。剔除双方已选禁与对手全局锁。未建模版本禁用和后续抢选，分值仅用于排序。",
    ]
    for a in bans[:8]:
        lines.append(
            f"\n- {a['date']} {a['ban_team']} 对 {a['opponent']} G{a['game']} 第 {a['step']} 手禁 {h[a['actual']]['name']}，M1 建议 "
            + "、".join(h[x["id"]]["name"] for x in a["M1"])
        )
    from src.analytics.review import review

    lines.extend(review(games, h, oof, data))
    (WEB / "ban_and_residual.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False)
    )
    (REPORT / "sprint1_v2.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
