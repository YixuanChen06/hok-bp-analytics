"""Local-only scoreboard prototype. All OCR rows require explicit human signoff."""

import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from src.ingame.validate_milestones import DIR, STATS

KEYS = [k for k in STATS if not k.endswith("alive")]


def boxes(frame, config):
    h, w = frame.shape[:2]
    for k, (x, y, u, v) in config.items():
        if not 0 <= x < u <= 1 or not 0 <= y < v <= 1:
            raise ValueError(k)
        yield k, (round(x * w), round(y * h), round(u * w), round(v * h))


def preview(frame, config):
    import cv2

    out = frame.copy()
    for k, (x, y, u, v) in boxes(frame, config):
        cv2.rectangle(out, (x, y), (u, v), (0, 0, 255), 2)
        cv2.putText(out, k, (x, v + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    return out


def usable(frame):
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray.mean() > 12 and cv2.Laplacian(gray, cv2.CV_64F).var() > 15


def parse(k, text):
    t = text.strip().lower().replace("：", ":").replace(",", "")
    if k == "time":
        m = re.fullmatch(r"(\d{1,2}):([0-5]\d)", t)
        return int(m[1]) * 60 + int(m[2]) if m else None
    if "gold" in k and re.fullmatch(r"\d+(\.\d+)?[k万]", t):
        return round(float(t[:-1]) * (1000 if t[-1] == "k" else 10000))
    return int(t) if re.fullmatch("[0-9]+", t) else None


def clean(rows):
    last = None
    clock = -1
    for row in rows:
        t = row.get("t_sec")
        if t is None or t <= clock:
            continue
        flags = []
        for k in KEYS:
            val = row.get(k)
            if val is None or (k.endswith("towers") and val > 9):
                flags.append(k)
            elif last:
                delta = val - last[k]
                if delta < 0 or (
                    "gold" in k and delta > 4000 * max(1, (t - last["t_sec"]) / 10)
                ):
                    flags.append(k)
        clock = t
        if not flags:
            last = row
        yield dict(row, outlier=bool(flags), issues="|".join(flags), needs_review=True)


def engine(name):
    try:
        if name == "rapidocr":
            from rapidocr_onnxruntime import RapidOCR

            ocr = RapidOCR()
            return lambda crop: "".join(x[1] for x in (ocr(crop)[0] or []))
        import easyocr

        reader = easyocr.Reader(["en"], gpu=False)
        return lambda crop: "".join(reader.readtext(crop, detail=0))
    except ImportError as e:
        raise SystemExit(
            "安装 pip install rapidocr-onnxruntime 或 pip install easyocr，或仅用 --save-preview"
        ) from e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("match_id")
    p.add_argument("--blue", required=True)
    p.add_argument("--red", required=True)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--save-preview", action="store_true")
    p.add_argument("--at", type=float, default=0)
    p.add_argument("--skip-sec", type=int, default=10)
    p.add_argument("--config", type=Path, default=DIR / "hud_roi_config.json")
    p.add_argument("--engine", choices=["rapidocr", "easyocr"], default="rapidocr")
    a = p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", a.match_id) or a.skip_sec <= 0 or a.at < 0:
        p.error("小局 ID、时间或步长错误")
    try:
        import cv2
    except ImportError:
        raise SystemExit("pip install opencv-python-headless")
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        p.error("无法读取视频")
    config = json.loads(a.config.read_text())
    folder = DIR / "replays"
    folder.mkdir(exist_ok=True)
    if not a.save_preview:
        read = engine(a.engine)
    sec = a.at
    rows = []
    while True:
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ok, image = cap.read()
        if not ok:
            break
        if a.save_preview:
            if not cv2.imwrite(
                str(folder / (a.match_id + "_preview.png")), preview(image, config)
            ):
                raise IOError("截图写入失败")
            return
        if usable(image):
            row = dict(video_sec=sec, blue=a.blue, red=a.red)
            for k, (x, y, u, v) in boxes(image, config):
                key = k
                if a.mirror and k != "time":
                    side, stat = k.split("_")
                    key = ("red" if side == "blue" else "blue") + "_" + stat
                row["t_sec" if k == "time" else key] = parse(
                    k, read(cv2.resize(image[y:v, x:u], None, fx=3, fy=3))
                )
            rows.append(row)
        sec += a.skip_sec
    cap.release()
    df = pd.DataFrame(clean(rows))
    if df.empty:
        p.error("无可用 HUD，请检查 --at 和 ROI")
    df["blue_alive"] = df["red_alive"] = ""
    df.to_csv(folder / (a.match_id + "_ocr_raw.csv"), index=False, mode="x")


if __name__ == "__main__":
    main()
