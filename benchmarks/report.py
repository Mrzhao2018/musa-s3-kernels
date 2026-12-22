"""Summarize recorded OJ results with the standard library."""
import csv
from pathlib import Path

with Path(__file__).with_name("s5000.csv").open(encoding="utf8") as stream:
    rows = list(csv.DictReader(stream))
scores = {}
for op in ("TopK", "MoE"):
    data = [r for r in rows if r["operator"] == op]
    best = max(data, key=lambda r: float(r["score"]))
    ms = float(best["weighted_geomean_ms"])
    ratio = float(data[0]["weighted_geomean_ms"]) / ms
    scores[op] = float(best["score"])
    print(f"{op:4} {best['version']:4} {scores[op]:.2f} pts | {ms:.6f} ms | {ratio:.2f}x vs initial")
print(f"Estimated composite: {0.4*scores['TopK'] + 0.6*scores['MoE']:.2f}")
