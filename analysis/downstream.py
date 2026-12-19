"""Resample the saved per-edge classifier results on both CelebA protocols."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from paired import FILE, HERE, SD, ci, load, read, weights
import numpy as np

METRICS = ("ex_flip", "ex_shift", "real_bacc", "real_brier")
TABLE = HERE / "classifier_scores.csv.gz"


def extract(folder):
    scores = read(folder / "downstream_study.json")
    vision = read(folder / "vision_downstream_quality.json")
    yield ["setting", "arm", "edge", *METRICS]
    for source, settings in [(scores, ("plans", "images")),
                             (vision, ("downstream_declared", "downstream_oracle_label"))]:
        for setting in settings:
            for arm, data in source[setting].items():
                for i, record in data["per_edge"].items():
                    yield [setting, arm, i, *[record[m] for m in METRICS]]


def contrast(arms, ids, components):
    means = {}
    boot = {}
    w = weights(components[ids])
    out = {"pairs": len(ids), "edge_ids": ids.tolist()}
    for arm, records in arms.items():
        x = np.array([records[i] for i in ids])
        assert np.isfinite(x).all()
        means[arm] = x.mean(0)
        boot[arm] = w @ x
    for b in arms:
        if b.endswith(("-pooled_dist", "_expand")):
            a = b.removesuffix("_expand").removesuffix("-pooled_dist") + "_dist"
            means[a + " - " + b] = means[a] - means[b]
            boot[a + " - " + b] = boot[a] - boot[b]
    for k in means:
        out[k] = {m: ci(means[k][j], boot[k][:, j]) for j, m in enumerate(METRICS)}
    return out


def summarize():
    data = {}
    with gzip.open(TABLE, "rt") as f:
        for row in csv.DictReader(f):
            records = data.setdefault(row["setting"], {}).setdefault(row["arm"], {})
            records[int(row["edge"])] = [float(row[m]) for m in METRICS]
    protocol = load(FILE)["celeba", SD, 500, "direct"]
    ids = protocol[:, 0].astype(int)
    strict = protocol[:, 1].astype(bool)
    out = {}
    for setting, arms in data.items():
        n = 32 if setting.startswith("downstream") else 64
        assert all(set(x) == set(range(n)) for x in arms.values())
        out[setting] = {split: contrast(arms, keep, protocol[:, 2]) for split, keep in [
            ("full", ids[:n]), ("disjoint", ids[:n][strict[:n]])]}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="Path to repro/results_v2/")
    parser.add_argument("--output", type=Path, default=HERE / "downstream_stats.json")
    args = parser.parse_args()
    if args.extract:
        rows = list(extract(args.extract))
        with gzip.open(TABLE, "wt") as f:
            csv.writer(f).writerows(rows)
    args.output.write_text(json.dumps(summarize(), indent=1, allow_nan=False) + "\n")
