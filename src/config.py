from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
META = ROOT / "data/metadata/hero_meta.csv"
REPORT = ROOT / "reports"
WEB = ROOT / "web/data"
ALPHA, K, BASE, SCALE = 0.78, 24, 1500.0, 400.0
HALF_LIFE, D, L2, PRIOR = 365.0, 6, 22.0, 20
SIDES = ("blue", "red")
