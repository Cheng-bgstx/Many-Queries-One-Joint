"""Image discrepancy as a function of the number of decoded samples.

    python analysis/budgets.py --protocol code/protocol --output out.json
    python analysis/budgets.py --extract ROOT --protocol code/protocol --output out.json

The default replays the paired inference from budget_scores.json.gz.
Extraction refreshes the scores from ROOT/repro/results_v2* and runs_v2*.
Only NumPy, paired.py and Python's standard library are required.

At a fixed budget, independently subsample each of the three streams without
replacement. Within a stream use the same indices across arms and planners.
The primary estimate averages over all choices of indices analytically.
Repeated random permutations are only a check on that calculation. They
reuse images and are never treated as independent experimental replicates.

All intervals concern variation over requests conditional on the collected
streams and fitted systems. A budget of n describes a conditional expectation,
not the uncertainty in a new run that generated only n images per stream.
"""

import argparse
import gzip
from itertools import combinations
import json
from math import comb
import os
from pathlib import Path
import tempfile

import paired
import numpy as np

SCORES = Path(__file__).with_name("budget_scores.json.gz")
SIZES = (50, 100, 200, 250)
LABELS = (*map(str, SIZES), "original")
ARMS = ("_expand", "_dist")
METRICS = ("ex", "s2", "raw", "null")
REPEATS, SEED = 32, 20261212


def tv_table(total, n):
    """Expected |X-Y|/(2n) for independent hypergeometric cell counts.

    Rows and columns index full-stream counts K,L. The expected minimum
    is sum_{j=1}^n Pr(X>=j) Pr(Y>=j), and |X-Y|=X+Y-2 min(X,Y).
    Cells within a stream need not be independent for the sum over cells.
    """
    k = np.arange(total + 1)
    if n == total:
        return np.abs(k[:, None]-k[None, :])/(2*total)
    pmf = np.zeros((total+1, n+1))
    denominator = comb(total, n)
    for size in range(total+1):
        for j in range(max(0, n+size-total), min(n, size)+1):
            pmf[size, j] = comb(size, j)*comb(total-size, n-j)/denominator
    tails = np.cumsum(pmf[:, :0:-1], axis=1)
    assert np.allclose(pmf.sum(1), 1) and np.allclose(tails.sum(1), n*k/total)
    return np.add.outer(k, k)/(2*total) - tails @ tails.T/n


def squared(counts, n):
    """Sum over cells, then average over triples. Last two axes are stream, cell.

    Uniform subsampling preserves the average over distinct coarse pairs
    (a U-statistic). Independent index draws in different streams preserve
    each cross product. The conditional expectation at every n therefore
    equals the full-stream statistic. Population unbiasedness additionally
    requires independent streams of i.i.d. observations.
    """
    c, u, v = np.moveaxis(counts/n, -2, 0)
    triples = c.shape[-1]//8
    cross = (u*v - c*(u+v)).sum(-1)/triples
    return (n*(c*c).sum(-1)/triples - 1)/(n-1) + cross


def exact(counts, total, tables):
    """One row per budget with ex, s2, raw and null scores."""
    c, u, v = counts
    raw = tables[:, c, u].sum(1)/(len(c)//8)
    null = tables[:, u, v].sum(1)/(len(c)//8)
    s2 = np.full(len(raw), squared(counts, total))
    return np.column_stack((raw-null, s2, raw, null))


def random_subsets(ids, order, cells):
    """Nested budgets within each random permutation, common across arms."""
    counts = np.zeros((REPEATS, 3, cells), dtype=np.int64)
    offsets = np.arange(REPEATS)[:, None, None]*cells
    scores = []
    start = 0
    for n in SIZES:
        for j in range(3):
            key = ids[j, order[:, j, start:n]] + offsets
            chunk = np.bincount(key.ravel(), minlength=REPEATS*cells)
            counts[:, j] += chunk.reshape(REPEATS, cells)
        c, u, v = np.moveaxis(counts, 1, 0)
        ex = (np.abs(c-u) - np.abs(u-v)).sum(1)/(2*n*(cells//8))
        scores.append(np.column_stack((ex, squared(counts, n))))
        start = n
    return np.stack(scores, axis=1)


def extract(root, manifests):
    result = {"labels": LABELS, "metrics": METRICS, "repeats": REPEATS, "seed": SEED, "domains": {}}
    # Layout per pair: planner, arm, budget, metric. The repetition diagnostic
    # retains only mean paired differences per setting, never individual images.
    for di, domain in enumerate(paired.DOMAINS):
        suffix = "" if domain == "celeba" else "_" + domain
        folder = root / "repro" / ("results_v2" + suffix)
        attrs = paired.read(root / "repro" / ("runs_v2" + suffix) / "attrs_selected.json")
        if manifests:
            assert attrs == paired.read(manifests/domain/"attrs_selected.json")
            for name in ("edges_validation.json", "edges_test.json"):
                assert paired.read(folder/name) == paired.read(manifests/domain/name)
        edges, _, keep, groups = paired.protocol(folder)
        total = 500 if domain == "celeba" else 250
        tables = np.stack([tv_table(total, n) for n in (*SIZES, total)])
        scores, samples = [], np.zeros((len(paired.LLMS), REPEATS, len(SIZES), 2))
        for i in np.flatnonzero(keep):
            opened = sorted(set(range(len(attrs))) - set(map(int, edges[i]["coarse"])))
            a, b, c = np.array(list(combinations(opened, 3))).T
            rng = np.random.default_rng([SEED, di, i])
            order = rng.permuted(np.broadcast_to(np.arange(total), (REPEATS, 3, total)), axis=2)
            cells = 8*len(a)
            row = []
            for j, model in enumerate(paired.LLMS):
                values = []
                for arm, sign in zip(ARMS, (-1, 1)):
                    path = folder / f"img_{paired.SD}_{model}{arm}" / f"edge{i:03d}.npz"
                    with np.load(path) as z:
                        x = np.stack([z["dec_"+s] for s in ("coarse", "mix1", "mix2")])
                    assert x.shape == (3, total, len(attrs)) and np.isin(x, (0, 1)).all()
                    ids = 4*x[:, :, a] + 2*x[:, :, b] + x[:, :, c] + 8*np.arange(len(a))
                    ids = np.ascontiguousarray(ids)
                    counts = np.array([np.bincount(t.ravel(), minlength=cells) for t in ids])
                    values.append(exact(counts, total, tables))
                    check = random_subsets(ids, order, cells)
                    if total == SIZES[-1]:
                        assert np.allclose(check[:, -1], values[-1][-1, :2], atol=1e-12)
                    samples[j] += sign*check
                row.append(values)
            scores.append(row)
        result["domains"][domain] = {
            "ids": np.flatnonzero(keep).tolist(), "components": groups[keep].tolist(),
            "total": total, "scores": np.asarray(scores).tolist(),
            "random_deltas": (samples/len(scores)).tolist()}
        print(domain, len(scores), "disjoint pairs scored", flush=True)
    return result

def interval_summary(mean, draws, index, samples=None, adjust=False):
    """Arm and delta point estimates with pointwise request intervals."""
    out = {}
    for j, metric in enumerate(METRICS):
        x, z = mean[:, index, j], draws[:, :, index, j]
        delta, bootstrap = x[1]-x[0], z[:, 1]-z[:, 0]
        values = {"expansion": paired.ci(x[0], z[:, 0]),
                  "conditional": paired.ci(x[1], z[:, 1]),
                  "delta": paired.ci(delta, bootstrap)}
        if adjust and j < 2:
            # Each fixed budget and metric has its own family of 12 tests.
            values["delta_bonf12"] = paired.ci(delta, bootstrap, .05/12)
            if j == 0 and index < len(SIZES):
                values["delta_bonf48"] = paired.ci(delta, bootstrap, .05/48)
        if samples is not None and index < len(SIZES) and j < 2:
            sub = samples[:, index, j]
            values["random_check"] = {
                "mean": float(sub.mean()), "sd": float(sub.std(ddof=1)),
                "negative": int((sub < 0).sum()), "range": [float(sub.min()), float(sub.max())]}
        out[metric] = values
    return out


def resample(w, scores):
    return (w @ scores.reshape(len(scores), -1)).reshape(len(w), *scores.shape[1:])


def summarize(data, manifests=None):
    assert tuple(data["labels"]) == LABELS and tuple(data["metrics"]) == METRICS
    assert data["repeats"] == REPEATS and data["seed"] == SEED
    out = {"replicates": paired.B, "seed": SEED, "subsample_checks": REPEATS,
           "delta": "conditional minus expansion", "domains": {},
           "budgets": {label: {"settings": {}, "domain_means": {}} for label in LABELS}}
    budgets = out["budgets"]
    # Separate domain resampling for the equal-domain macro-mean. Within
    # each domain one row includes all teachers, methods and budgets.
    rng = np.random.default_rng(SEED)
    macro_mean = macro_draws = macro_check = 0.
    for domain in paired.DOMAINS:
        row = data["domains"][domain]
        ids = row["ids"]
        components = np.array(row["components"])
        n = len(ids)
        assert n == len(components) and n == len(set(ids)) and ids == sorted(ids)
        if manifests:
            _, _, keep, groups = paired.protocol(manifests/domain)
            assert ids == np.flatnonzero(keep).tolist() and np.array_equal(groups[keep], components)
        x = np.asarray(row["scores"])
        mc = np.asarray(row["random_deltas"])
        assert x.shape == (n, len(paired.LLMS), 2, len(LABELS), len(METRICS))
        assert mc.shape == (len(paired.LLMS), REPEATS, len(SIZES), 2)
        assert np.isfinite(x).all() and np.isfinite(mc).all()
        assert np.allclose(x[..., 0], x[..., 2]-x[..., 3], atol=1e-12)
        assert np.all(x[..., 1] == x[..., :1, 1])
        assert row["total"] == (500 if domain == "celeba" else 250)
        if row["total"] == 250:
            assert np.array_equal(x[..., -1, :], x[..., -2, :])
        clusters, inverse = np.unique(components, return_inverse=True)
        k = len(clusters)
        out["domains"][domain] = {"pairs": n, "clusters": k, "original_n": row["total"]}
        # Match the existing paired.py resampling exactly in each setting.
        w = paired.weights(components)
        for j, model in enumerate(paired.LLMS):
            mean = x[:, j].mean(axis=0)
            draws = resample(w, x[:, j])
            for b, label in enumerate(LABELS):
                item = interval_summary(mean, draws, b, mc[j], adjust=True)
                budgets[label]["settings"].setdefault(domain, {})[model] = item
        # Average the three teachers before aggregating over request pairs.
        averaged = x.mean(axis=1)
        mean = averaged.mean(axis=0)
        draws = resample(w, averaged)
        for b, label in enumerate(LABELS):
            budgets[label]["domain_means"][domain] = interval_summary(mean, draws, b)
        # Draw the four domains independently. Never align bootstrap draws
        # produced by resetting the generator to the same seed for each domain.
        count = rng.multinomial(k, np.full(k, 1/k), size=paired.B)[:, inverse]
        w = count/count.sum(1, keepdims=True)
        macro_mean += mean/len(paired.DOMAINS)
        macro_draws += resample(w, averaged)/len(paired.DOMAINS)
        macro_check += mc.mean(axis=0)/len(paired.DOMAINS)
    for b, label in enumerate(LABELS):
        report = budgets[label]
        report["macro"] = interval_summary(macro_mean, macro_draws, b, macro_check)
        for metric in ("ex", "s2"):
            stats = [r[metric] for models in report["settings"].values() for r in models.values()]
            report[metric + "_negative"] = sum(s["delta"][0] < 0 for s in stats)
            report[metric + "_negative_bonf12"] = sum(s["delta_bonf12"][2] < 0 for s in stats)
            if b < len(SIZES) and metric == "ex":
                report["ex_negative_bonf48"] = sum(s["delta_bonf48"][2] < 0 for s in stats)
    # Difference in differences, preserving the same pairs in each draw.
    effects = macro_mean[1]-macro_mean[0]
    draws = macro_draws[:, 1]-macro_draws[:, 0]
    out["macro_delta_250_minus_50"] = {
        metric: paired.ci(effects[3, j]-effects[0, j], draws[:, 3, j]-draws[:, 0, j])
        for j, metric in enumerate(METRICS)}
    return out


def save(path, data):
    """Replace only after a complete temporary write in the destination directory."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if tmp.read_bytes() != data:
            raise IOError(f"Incomplete write for {path}")
        tmp.chmod(0o644)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def encode(data):
    return gzip.compress(json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, help="Directory of domain manifests")
    parser.add_argument("--extract", type=Path, help="Rebuild scores from original decoded streams")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    blob = encode(extract(args.extract, args.protocol)) if args.extract else SCORES.read_bytes()
    result = summarize(json.loads(gzip.decompress(blob)), args.protocol)
    if args.extract:
        save(SCORES, blob)
    save(args.output, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
