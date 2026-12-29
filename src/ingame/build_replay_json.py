import json
from src.ingame.dynamic_wp import predict
from src.ingame.validate_milestones import DIR, master, read, check, STATS
from src.config import WEB


def build():
    wp = json.loads((WEB / "ingame_wpa.json").read_text())
    out = dict(
        prototype_only=True,
        source="本地 HUD OCR + 人工复核，仅作回放展示，不参与训练",
        cases=[],
    )
    if wp["meta"]["is_demo"]:
        return out
    ref = master()
    for path in sorted((DIR / "replays").glob("*_reviewed.csv")):
        key = path.name.removesuffix("_reviewed.csv")
        r = ref.loc[key]
        d = read(path)
        check(
            len(d) > 1
            and d.needs_review.str.lower().isin(["false", "0"]).all()
            and d.outlier.str.lower().isin(["false", "0"]).all(),
            "尚未完成复核",
        )
        for s in ("blue", "red"):
            check(d[s].eq(r[s]).all(), "队名不符 " + s)
        for col in ["t_sec", *STATS]:
            check(d[col].str.fullmatch("[0-9]+").all(), col)
            d[col] = d[col].astype(int)
            if col.endswith("alive"):
                check(d[col].max() <= 5, col)
            else:
                check(d[col].is_monotonic_increasing, col)
            if col.endswith("towers"):
                check(d[col].max() <= 9, col)
        check(d.t_sec.is_unique and d.t_sec.max() <= int(r.duration_sec), "时间异常")
        d["prior"] = r.prior
        d["prob"] = predict(d, wp["coefficients"])
        out["cases"].append(
            dict(
                id=key,
                blue=r.blue,
                red=r.red,
                frames=d[["t_sec", *STATS, "prob"]].to_dict("records"),
            )
        )
    return out


if __name__ == "__main__":
    (WEB / "replay_timeline.json").write_text(
        json.dumps(build(), ensure_ascii=False, allow_nan=False)
    )
