"""Compare decoded coarse images to expansion and to CelebA training labels.

    python analysis/channel.py --protocol code/protocol --output out.json
    python analysis/channel.py --extract ROOT --protocol code/protocol --output out.json

Requires only Python 3.9+ and NumPy. Replay uses the released scalar moments.
Extraction refreshes channel_scores.csv.gz from ROOT/data/celeba64 and
ROOT/repro/{results_v2,runs_v2}. It uses the original SDXL-Turbo renders.

For each open triple use the squared Euclidean distance of its eight cell
probabilities. Average over triples within a request, then over requests.
Intervals condition on the original fits, streams and empirical reference.
The paired U-statistic assumes independent rows, allowing dependence between
methods in a row. Finite-sample estimates may be negative.
"""
import argparse
import csv
import gzip
import io
from itertools import combinations
import json
from math import comb
import os
from pathlib import Path
import tempfile

import numpy as np

SCORES = Path(__file__).with_name("channel_scores.csv.gz")
MODELS = ("qwen2.5-3b", "llama3.1-8b", "qwen3-8b")
ARMS = {"pooled": "-pooled_dist", "conditional": "_dist"}
N, REPLICATES, SEED = 500, 100_000, 20261212
MOMENTS = ("xx", "yy", "xy", "paired_agreement", "xq", "qq")
HEADER = ("model", "arm", "edge", "component", "n", "support", "triples", *MOMENTS)


def read(path):
    return json.loads(path.read_text())


def protocol(folder):
    """Use all three request keys both for held-out status and for clustering."""
    def keys(edge):
        s = {int(i): v for i, v in edge["coarse"].items()}
        r = edge["refinement_factor"]
        assert r not in s
        return {tuple(sorted(q.items())) for q in (s, s | {r: 0}, s | {r: 1})}

    seen = set().union(*(keys(e) for e in read(folder / "edges_validation.json")))
    edges = sorted(read(folder / "edges_test.json"), key=lambda e: e["id"])
    assert [e["id"] for e in edges] == list(range(64)) and len(seen) == 748
    requests = [keys(e) for e in edges]
    groups = np.arange(len(edges))
    for i, req in enumerate(requests):
        for j in range(i):
            if req & requests[j]:
                groups[groups == groups[i]] = groups[j]
    selected = {i: (int(groups[i]), e["support"], comb(16-len(e["coarse"]), 3))
                for i, e in enumerate(edges) if requests[i].isdisjoint(seen)}
    assert len(selected) == 56 and len({v[0] for v in selected.values()}) == 55
    return edges, selected


def cells(records, triples):
    i, j, k = triples.T
    return 4*records[:, i] + 2*records[:, j] + records[:, k]


def histogram(ids):
    flat = (ids + 8*np.arange(ids.shape[1])).ravel()
    return np.bincount(flat, minlength=8*ids.shape[1]).reshape(-1, 8)/len(ids)


def inner(a, b):
    return float((a*b).sum(axis=1).mean())


def distances(n, xx, yy, xy, paired_agreement, xq, qq):
    """x,y are fitted-arm and expansion histograms, q the exact target.

    For one-hot cell labels X_i and Y_i, set Z_i = X_i - Y_i. The sum over
    i != j of Z_i dot Z_j equals ||sum_i Z_i||^2 - sum_i ||Z_i||^2.
    The second term is twice the number of mismatched paired cells.
    For the fixed q, only the self-collision of the fitted arm needs correction.
    """
    teacher = (n*(xx + yy - 2*xy) - 2*(1 - paired_agreement))/(n-1)
    target = (n*xx - 1)/(n-1) - 2*xq + qq
    return teacher, target


def extract(root, manifests=None):
    folder = root / "repro/results_v2"
    attrs = read(root / "repro/runs_v2/attrs_selected.json")
    assert len(set(attrs)) == len(attrs) == 16
    if manifests:
        assert attrs == read(manifests / "attrs_selected.json")
        for name in ("edges_validation.json", "edges_test.json"):
            assert read(folder / name) == read(manifests / name)
    edges, selected = protocol(folder)
    base = root / "data/celeba64"
    names = read(base / "attrs40_names.json")
    with np.load(base / "splits.npz") as split:
        train = np.load(base / "attrs40.npy")[split["train"]][:, [names.index(a) for a in attrs]]
    assert np.isin(train, (0, 1)).all()

    for i, (group, support, count) in selected.items():
        e = edges[i]
        cols = list(map(int, e["coarse"]))
        matched = train[(train[:, cols] == list(e["coarse"].values())).all(axis=1)]
        assert len(matched) == support
        assert abs(matched[:, e["refinement_factor"]].mean()-e["q_r1"]) < 1e-12
        triples = np.array(list(combinations(sorted(set(range(16))-set(cols)), 3)))
        assert len(triples) == count
        # All matching training rows enter the empirical law, with multiplicity.
        q = sum(len(a)*histogram(cells(a, triples)) for a in
                np.array_split(matched, (support+4095)//4096))/support

        def decoded(arm):
            path = folder / f"img_sdxl-turbo_{arm}" / f"edge{i:03d}.npz"
            with np.load(path) as z:
                records = z["dec_coarse"]
            assert records.shape == (N, 16) and np.isin(records, (0, 1)).all()
            return cells(records, triples)

        for model in MODELS:
            y = decoded(model + "_expand")
            hy = histogram(y)
            for arm, suffix in ARMS.items():
                x = decoded(model + suffix)
                hx = histogram(x)
                yield (model, arm, i, group, N, support, count, inner(hx, hx), inner(hy, hy),
                       inner(hx, hy), float((x == y).mean()), inner(hx, q), inner(q, q))


def summarize(blob, manifests=None):
    meta, records = {}, {}
    rows = csv.DictReader(io.StringIO(gzip.decompress(blob).decode("utf-8")))
    assert tuple(rows.fieldnames) == HEADER
    for row in rows:
        i, group, n, support, count = (int(row[k]) for k in HEADER[2:7])
        key = row["model"], row["arm"], i
        assert n == N and key not in records
        assert meta.setdefault(i, (group, support, count)) == (group, support, count)
        moments = [float(row[k]) for k in MOMENTS]
        assert all(0 <= m <= 1 for m in moments)
        records[key] = distances(n, *moments)
    if manifests:
        assert protocol(manifests)[1] == meta
    ids = sorted(meta)
    assert set(records) == {(m, a, i) for m in MODELS for a in ARMS for i in ids}
    groups, inverse = np.unique([meta[i][0] for i in ids], return_inverse=True)
    k = len(groups)
    assert len(ids) == 56 and k == 55
    # The same cluster counts are used for all methods, planners and references.
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(k, np.full(k, 1/k), size=REPLICATES)[:, inverse]
    weights = weights/weights.sum(axis=1, keepdims=True)
    result = {"pairs": len(ids), "components": k, "n": N, "replicates": REPLICATES, "seed": SEED,
              "delta": "conditional minus pooled", "models": {}}
    for model in MODELS:
        result["models"][model] = {}
        for j, ref in enumerate(("teacher", "target")):
            scores = {a: np.array([records[model, a, i][j] for i in ids]) for a in ARMS}
            scores["delta"] = scores["conditional"] - scores["pooled"]
            summary = {}
            for arm, x in scores.items():
                draws = weights @ x
                summary[arm] = [float(x.mean()), *np.quantile(draws, [.025, .975]).tolist()]
                if arm == "delta":
                    # Six two-sided tests, one per planner and reference.
                    tail = .025/(2*len(MODELS))
                    bounds = np.quantile(draws, [tail, 1-tail]).tolist()
                    summary["delta_bonf6"] = [float(x.mean()), *bounds]
            result["models"][model][ref] = summary
    return result


def save(path, payload):
    """Replace a file only after verifying a complete write in its directory."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if tmp.read_bytes() != payload:
            raise IOError(f"Incomplete write for {path}")
        tmp.chmod(0o644)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, help="Directory containing celeba/ manifests")
    parser.add_argument("--extract", type=Path, help="Rebuild the packaged scores from a project root")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifests = args.protocol / "celeba" if args.protocol else None
    if args.extract:
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(extract(args.extract, manifests))
        blob = gzip.compress(stream.getvalue().encode("utf-8"), mtime=0)
    else:
        blob = SCORES.read_bytes()
    out = summarize(blob, manifests)
    if args.extract:
        save(SCORES, blob)
    save(args.output, (json.dumps(out, indent=2, allow_nan=False) + "\n").encode("utf-8"))
