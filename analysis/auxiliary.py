"""CelebA internal plan audit. Uses only NumPy + paired.py.

python auxiliary.py --output auxiliary.json
python auxiliary.py --protocol ../code/protocol --output auxiliary.json
python auxiliary.py --extract /path/to/repro --output auxiliary.json

Extraction uses the saved accepted test records and fitted mixtures. No model
inference, fit or API call is performed. The default uses released edge scores.
The pooled column covers the three main planners at n=500. It uses the same
sampled internal weight, edge seeds and null correction as the dist column.
"""
import argparse
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path
from paired import AUX, HERE, LLMS, ci, hist, protocol, read, weights
import numpy as np

FILE = HERE / "auxiliary_scores.csv.gz"
SIZES = {**{m: (100, 500) for m in LLMS}, **{m: (100, 250) for m in AUX[:4]},
         **{m: (100,) for m in AUX[4:]}}


def streams(z, params, ev, rng, n, dist):
    if not dist:
        x = z[tuple(sorted(ev.items()))][:2*n]
    else:
        # Same operation order as MixtureJoint in v2/core.py.
        lp, logits = params
        lp = lp.copy()
        for k, v in ev.items():
            lp -= np.logaddexp(0., -logits[:, k] if v else logits[:, k])
        idx = rng.choice(len(lp), 2*n, p=np.exp(lp - np.logaddexp.reduce(lp)))
        x = (rng.random((2*n, 16)) < 1/(1 + np.exp(-logits[idx]))).astype(np.int8)
        for k, v in ev.items():
            x[:, k] = v
    assert x.shape == (2*n, 16) and np.isin(x, [0, 1]).all()
    assert all((x[:, k] == v).all() for k, v in ev.items())
    return x


def audit(z, params, e, n, dist):
    rng = np.random.default_rng([e["id"], 31])
    ev = {int(k): v for k, v in e["coarse"].items()}
    r = e["refinement_factor"]
    cols = np.array(list(combinations(sorted(set(range(16))-ev.keys()), 3)))
    c, a, b = [streams(z, params, key, rng, n, dist) for key in (ev, ev | {r:0}, ev | {r:1})]
    # As a sensitivity check, split the parent into alternating rows.
    out = []
    u = rng.random((2, n))
    checks = [(c[:n], c[n:, r].mean()), (c[::2], c[1::2, r].mean())]
    if dist:
        lp, logits = params
        post = lp.copy()
        for k, v in ev.items():
            post -= np.logaddexp(0., -logits[:, k] if v else logits[:, k])
        prob = np.exp(post - np.logaddexp.reduce(post))
        checks.append((c[:n], prob @ (1 / (1 + np.exp(-logits[:, r])))))
    for x, p in checks:
        mix = np.empty((2*n, 16), np.int8)
        mask = (u < p).ravel()
        mix[mask], mix[~mask] = b[:mask.sum()], a[:(~mask).sum()]
        h0, h1, h2 = [hist(s, cols) for s in (x, mix[:n], mix[n:])]
        out.append(.5*(np.abs(h0-h1) - np.abs(h1-h2)).sum(1).mean())
    return out


def extract(root):
    rs = root / "results_v2"
    edges, _, strict, groups = protocol(rs)
    yield ["model", "n", "edge", "disjoint", "component", "expand", "expand_alt", "dist", "dist_alt", "dist_exact_weight", "pooled"]
    for m, sizes in SIZES.items():
        with np.load(rs / f"llm_plans_{m}_test.npz") as saved:
            z = {tuple(sorted((int(k), v) for k,v in json.loads(s).items())): saved[s] for s in saved}
        with np.load(root / "runs_v2" / f"mixture_{m}_distilled.npz") as fit:
            params = fit["log_pi"].astype(float), fit["logit_t"].astype(float)
        if m in LLMS:
            with np.load(root / "runs_v2" / f"mixture_{m}-pooled_distilled.npz") as fit:
                pooled = fit["log_pi"].astype(float), fit["logit_t"].astype(float)
        for n in sizes:
            for i, e in enumerate(edges):
                internal = audit(None, pooled, e, n, True)[0] if m in LLMS and n == 500 else ""
                yield [m, n, i, int(strict[i]), groups[i],
                       *audit(z, params, e, n, False), *audit(z, params, e, n, True), internal]


def summarize(path, check=None):
    data = {}
    with gzip.open(path, "rt") as f:
        for row in csv.DictReader(f):
            m, n = row.pop("model"), int(row.pop("n"))
            if m not in LLMS or n != 500:
                if row.pop("pooled") != "":
                    raise ValueError("Unexpected pooled score outside the main n=500 comparison")
            data.setdefault((m, n), []).append(list(map(float, row.values())))
    assert set(data) == {(m, n) for m in SIZES for n in SIZES[m]}
    keys = ["expand", "expand_alt", "dist", "dist_alt", "dist_exact_weight", "delta", "delta_alt"]
    selected = np.array(next(iter(data.values())))[:, :3]
    assert np.array_equal(selected[:, 0], np.arange(64))
    if check:
        strict, groups = protocol(check / "celeba")[2:]
        assert np.array_equal(selected[:, 1:], np.stack((strict, groups), 1))
    out = {}
    for s, keep in [("all", np.ones(64, bool)), ("disjoint", selected[:, 1].astype(bool))]:
        w = weights(selected[keep, 2])
        out[s] = {}
        for (m, n), rows in data.items():
            arr = np.array(rows)
            assert np.array_equal(arr[:, :3], selected) and np.isfinite(arr).all()
            x = arr[keep, 3:8]
            x = np.column_stack((x, x[:, 2:4] - x[:, :2]))
            scores = {k: ci(r.mean(), w @ r) for k, r in zip(keys, x.T)}
            if m in LLMS and n == 500:
                pooled = arr[keep, 8]
                scores["pooled"] = ci(pooled.mean(), w @ pooled)
            out[s].setdefault(str(n), {})[m] = scores
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "auxiliary.json")
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    if args.extract:
        rows = list(extract(args.extract))
        with gzip.open(FILE, "wt") as f:
            csv.writer(f).writerows(rows)
    args.output.write_text(json.dumps(summarize(FILE, args.protocol), indent=1, allow_nan=False) + "\n")
