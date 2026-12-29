from src.config import ROOT, REPORT
import pandas as pd
from scipy.special import logit

DIR = ROOT / "data/ingame"
FILE = DIR / "ingame_milestones.csv"
STATS = [
    s + "_" + k
    for k in ("gold", "towers", "kills", "alive", "dragons")
    for s in ("blue", "red")
]
FIELDS = (
    "match_id series_id tournament match_date t_sec event_type".split()
    + STATS
    + "decision_id decision_side decision_action outcome_y_blue is_verified".split()
)
ACTIONS = "contest_dragon trade_tower concede_reset force_baron_push".split()
ANCHORS = {
    "start": 0,
    "snapshot_4m": 240,
    "snapshot_10m": 600,
    "snapshot_15m": 900,
    "snapshot_20m": 1200,
}
EVENTS = set(ANCHORS) | set(
    "first_blood first_tower tyrant overlord storm_dragon high_ground pre_decision post_decision end".split()
)


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def master():
    ref = read(DIR / "games.csv").set_index("match_id", verify_integrity=True)
    o = (
        read(REPORT / "oof.csv")
        .set_index("battle_id", verify_integrity=True)
        .loc[ref.index]
    )
    for k, j in [
        ("series_id", "match_id"),
        ("match_date", "date"),
        ("outcome_y_blue", "y"),
    ]:
        check((ref[k] == o[j]).all(), "主表不一致 " + k)
    ref["prior"] = logit(o.M1.astype(float))
    return ref


def validate(df, ref):
    check(set(FIELDS) <= set(df), "缺少列 " + str(set(FIELDS) - set(df)))
    d = df[FIELDS].copy().fillna("").astype(str)
    check(d.match_id.isin(ref.index).all(), "未知小局 match_id，请使用 games.csv")
    for key in ("series_id", "match_date", "tournament", "outcome_y_blue"):
        check((d[key] == d.match_id.map(ref[key].astype(str))).all(), "主表冲突 " + key)
    for k in STATS + ["t_sec", "is_verified", "outcome_y_blue"]:
        check(d[k].str.fullmatch("[0-9]+").all(), k + " 应为非负整数")
        d[k] = d[k].astype(int)
        limit = {"alive": 5, "towers": 9, "verified": 1, "blue": 1}.get(
            k.split("_")[-1]
        )
        if limit:
            check((d[k] <= limit).all(), k + " 越界")
    check(d.event_type.isin(EVENTS).all(), "未知事件")
    check(
        not d.duplicated(["match_id", "t_sec", "event_type", "decision_id"]).any(),
        "重复节点",
    )
    for event, t in ANCHORS.items():
        check(d.loc[d.event_type == event, "t_sec"].eq(t).all(), "锚点错误 " + event)
    for mid, g in d.groupby("match_id"):
        check(g.t_sec.is_monotonic_increasing, mid + " 时间倒退")
        check(g.t_sec.max() <= int(ref.at[mid, "duration_sec"]), mid + " 超出时长")
        check(
            (g.event_type == "end").sum() <= 1
            and ("end" not in set(g.event_type) or g.event_type.iloc[-1] == "end"),
            "终局位置错误",
        )
    mask = d.event_type.isin(["pre_decision", "post_decision"])
    check(
        d.loc[~mask, ["decision_id", "decision_side", "decision_action"]]
        .eq("")
        .all()
        .all(),
        "非决策行需清空决策字段",
    )
    a = d[mask]
    check(
        a.decision_side.isin(["blue", "red"]).all()
        and a.decision_action.isin(ACTIONS).all()
        and a.decision_id.str.strip().ne("").all(),
        "决策字段错误",
    )
    for key, g in a.groupby(["match_id", "decision_id"]):
        check(
            g.event_type.tolist() == ["pre_decision", "post_decision"]
            and g.t_sec.iloc[0] < g.t_sec.iloc[-1]
            and g.decision_action.nunique() == g.decision_side.nunique() == 1,
            str(key) + " 决策未配对",
        )
    d["prior"] = d.match_id.map(ref.prior)
    return d


def load(path=FILE):
    return validate(
        read(path if path.exists() else DIR / "ingame_milestones_template.csv"),
        master(),
    )


if __name__ == "__main__":
    d = load()
    print(
        "校验通过",
        len(d),
        "行，已复核涉及",
        d[d.is_verified == 1].match_id.nunique(),
        "局",
    )
