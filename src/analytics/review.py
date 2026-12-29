"""Prequential half-life selection and descriptive checks for the portfolio."""

import json
import numpy as np
from src.analytics.stats import draws, evaluate, interval, loss
from src.config import REPORT
from src.models.ablation import splits
from src.models.diagnose_side_prior import predict_window


def choose(history, start):
    if len(history) != 3 or any(w["end"] >= start for w in history):
        raise ValueError("内窗必须由三个更早结束的赛事组成")
    return min(history[0]["loss"], key=lambda d: sum(w["loss"][d] for w in history))


def review(games, h, oof, data):
    history = []
    selected = []
    windows = []
    grid = [365, 180, 90, 60, 30, 20, 14]
    preds = {d: [] for d in grid}
    for tr, va in splits(games, 7):
        day = va[0]["date"]
        if len(history) >= 3:
            choice = choose(history[-3:], day)
        _, results = predict_window(tr, va, h, grid)
        y = np.array([g["y"] for g in va])
        if len(history) >= 3:
            windows.append(
                dict(
                    window=va[0]["league"],
                    start=day,
                    inner=[x["season"] for x in history[-3:]],
                    last_inner_date=history[-1]["end"],
                    days=choice,
                    n=len(y),
                )
            )
            selected.extend(results[choice][1])
            for d in grid:
                preds[d].extend(results[d][1])
        history.append(
            dict(
                season=va[0]["league"],
                end=va[-1]["date"],
                loss={d: float(loss(y, p).sum()) for d, (_, p) in results.items()},
            )
        )
    ref = oof.M1.to_numpy()
    np.testing.assert_allclose(ref, preds[365], atol=1e-9)
    y = oof.y.to_numpy()
    groups = oof.match_id
    # Max absolute centered loss difference across fixed candidates, paired by series.
    differences = np.column_stack([loss(y, p) - loss(y, ref) for p in preds.values()])
    center = differences.mean(0)
    radius = np.quantile(
        [abs(differences[i].mean(0) - center).max() for i in draws(groups, 5000)], 0.95
    )
    scores = {d: evaluate(y, p, groups, ref) for d, p in preds.items()}
    for d, r in scores.items():
        if d != 365:
            r["simultaneous_ci"] = [r["delta_ll"] - radius, r["delta_ll"] + radius]
    nested = evaluate(y, selected, groups, ref)
    gate = evaluate(
        y, np.where(oof.season == oof.season.iloc[0], oof.M2a, oof.M3), groups, ref
    )
    bans = data["ban_examples"]
    hit = {}
    for model in ["M1", "M2a"]:
        for phase in (0, 1, 2):
            rows = [x for x in bans if not phase or x["phase"] == phase]
            success = np.array(
                [x["actual"] in [a["id"] for a in x[model]] for x in rows]
            )
            hit[f"{model}/{phase}"] = dict(
                n=len(rows),
                hits=int(success.sum()),
                rate=success.mean(),
                ci=interval(
                    [
                        success[i].mean()
                        for i in draws([x["series"] for x in rows], 2000)
                    ]
                ),
            )
    output = dict(
        windows=windows,
        grid=scores,
        nested=nested,
        gate_vs_m1=gate,
        ban_hit=hit,
        fold_losses=history,
    )
    data["review"] = dict(
        simultaneous_ci=scores[30]["simultaneous_ci"],
        nested=nested,
        gate_vs_m1=gate,
        ban_hit=hit,
    )
    (REPORT / "selection_review.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)
    )
    lines = [
        "",
        "## 短半衰期复核",
        "每个外窗前以最近三个已完赛窗口的逐局 Log-Loss 总和选档，各内窗仅用更早日期训练。每窗冻结截距与英雄权重，赛前 Elo 仍按日更新。固定档采用 5,000 次系列赛配对重采样，对六项相对 M1 的差值取最大绝对中心化偏差构造同时区间。嵌套策略与门槛对照为普通配对区间，条件于已有预测，不含重训不确定性。",
        "",
        "天数 / 策略 | Log-Loss | Brier | AUC | 对 M1 的 ΔLL [95%]",
        "---|---:|---:|---:|---:",
    ]
    for k, r in [*scores.items(), ("嵌套选档", nested), ("校准门槛 M2a", gate)]:
        l, u = r.get("simultaneous_ci", r["delta_ll_ci"])
        lines.append(
            f"{k} | {r['logloss']:.6f} | {r['brier']:.6f} | {r['auc']:.6f} | {r['delta_ll']:+.6f} [{l:+.6f}, {u:+.6f}]"
        )
    for w in windows:
        lines.append(
            f"\n- {w['window']}，n={w['n']}，内窗截至 {w['last_inner_date']}，选择 {w['days']} 天。"
        )
    lines += [
        "",
        "这些窗口已用于探索。保留原 M1，等待未参与设计的新赛季。",
        "",
        "## 业务复盘",
        "按四窗合计 n ≥ 50，在阵容增量与残差反号的队伍中取收缩残差的两端。区间按系列赛重采样，未针对挑选极值校正。",
    ]
    teams = [
        t
        for t in data["team_residuals"]
        if t["season"] == "all" and t["n"] >= 50 and t["bp"] * t["shrunk"] < 0
    ]
    for fn in (max, min):
        t = fn(teams, key=lambda t: t["shrunk"])
        lines.append(
            f"\n- {t['team']} n={t['n']}，平均 BP {t['bp']*100:+.2f} pp，收缩残差 {t['shrunk']*100:+.2f} pp，95% [{t['ci'][0]*100:+.2f}, {t['ci'][1]*100:+.2f}] pp。"
        )
    for name in ["前期", "后期"]:
        a = data["duration_curves"]["groups"][name]
        lines.append(
            f"\n- {name}标签，<12 分钟与 ≥20 分钟两组的队伍出场记录分别为 "
            + "、".join(
                f"{x['wr']:.2%}（n={x['n']}，Wilson 95% {x['ci'][0]:.2%}–{x['ci'][1]:.2%}）"
                for x in (a[0], a[-1])
            )
            + f"。长局组减短局组 {(a[-1]['wr']-a[0]['wr'])*100:+.2f} pp。分组受赛后时长和标签选择影响。"
        )
    lines += [
        "",
        "实际 Ban 进入同一手 Top-3 的比例，分母包括所有抽取状态。按系列赛重采样。重合度不衡量决策优劣。",
    ]
    for key, r in hit.items():
        model, phase = key.split("/")
        lines.append(
            f"\n- {model} {['全体','首轮','次轮'][int(phase)]} {r['hits']}/{r['n']} = {r['rate']:.2%}，95% [{r['ci'][0]:.2%}, {r['ci'][1]:.2%}]。"
        )
    return lines
