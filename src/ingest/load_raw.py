import csv
import json
from src.config import RAW, REPORT


def load():
    paths = list(RAW.rglob("battles.jsonl"))
    if len(paths) != 1:
        raise SystemExit(
            "须有唯一 battles.jsonl。空目录请运行 sh download.sh 下载 Fire-Phoenixs/kpl-bp-dataset"
        )
    root = paths[0].parent
    audit = []

    def read(name):
        path = root / name
        raw = path.read_bytes()
        encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
        data = raw.decode(encoding)
        if name.endswith(".csv"):
            rows = list(csv.DictReader(data.splitlines()))
        elif name.endswith(".jsonl"):
            rows = [json.loads(x) for x in data.splitlines() if x.strip()]
        else:
            rows = json.loads(data)
        keys = list(rows[0])
        summary = f"{name} {encoding} rows={len(rows)} fields={','.join(keys)}"
        print(summary, "sample=", str(rows[0])[:160])
        audit.append(
            dict(
                file=name,
                encoding=encoding,
                rows=len(rows),
                fields=keys,
                missing={k: sum(r.get(k) in ("", None) for r in rows) for k in keys},
                sample=rows[0],
            )
        )
        return rows

    matches, battles, heroes, players = map(
        read, ["matches.csv", "battles.jsonl", "heroes.json", "players.jsonl"]
    )
    read("draft-actions.csv")
    REPORT.mkdir(exist_ok=True)
    (REPORT / "schema.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf8"
    )

    def index(rows, key):
        lookup = {str(r[key]): r for r in rows}
        if len(lookup) != len(rows):
            raise ValueError(f"重复主键 {key}")
        return lookup

    series = index(matches, "match_id")
    index(battles, "battle_id")
    names = index(heroes, "hero_id")
    for g in battles:
        s = series[str(g["match_id"])]
        if g["date"] != s["date"] or str(g["league_id"]) != s["league_id"]:
            raise ValueError(g["battle_id"])
        g["date"] = s["date"]
        g["season"] = str(g["league_id"])
        for a in g["draft"]:
            a["id"] = str(a["hid"])
            a["hero"] = names[a["id"]]["hero"]
            a["side"] = {1: "blue", 2: "red"}[a["camp"]]
    return (
        sorted(battles, key=lambda g: (g["date"], g["match_id"], g["game_no"])),
        names,
        index(players, "battle_id"),
    )
