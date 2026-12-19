"""Full-budget independent and Chow–Liu fits, exact evaluation and CPU replay.

python analysis/trees.py --protocol code/protocol --output trees.json
python analysis/trees.py --extract ../.. --protocol code/protocol --output trees.json

Uses NumPy and paired.py. Extraction needs the original validation/test pools
and the benchmark labels under PROJECT/{repro,data}. The joint models see only
validation records. Scores are per parent request, with equal weight across pairs.
"""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path

from paired import DOMAINS, LLMS, ci, hist, protocol, read, train, weights
import numpy as np


SCORES = Path(__file__).with_name("tree_scores.json.gz")
METRICS = ("teacher", "fidelity", "weight", "separation", "lci", "teacher_nll", "target_nll")
ARMS = ("independent", "tree")


def key(assignments):
    return tuple(sorted((int(k), int(v)) for k, v in assignments.items()))


def checked_pool(path, requested, n, width, validation):
    with np.load(path) as z:
        names = {key(json.loads(s)): s for s in z}
        assert len(names) == len(z)
        assert requested <= names.keys()
        if validation:
            assert requested == names.keys()
        result = {}
        for q in sorted(requested):
            x = z[names[q]]
            assert x.shape[1] == width and (len(x) == n if validation else len(x) >= n)
            assert np.isin(x[:n], [0, 1]).all()
            assert all((x[:n, k] == v).all() for k, v in q)
            result[q] = x[:n].astype(np.int8)
    return result


def states(k):
    """All bit vectors with the first column as least significant bit."""
    return ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(np.int8)


def fit(records, grid):
    """Uniform pseudomass 2 in total, or 1/2 in each bivariate cell.

    Both models use the same smoothed singleton marginals. The tree adds
    pairwise corrections from a maximum mutual information spanning tree.
    """
    n, k = records.shape
    ones = (records.sum(0) + 1.) / (n + 2.)
    single = np.column_stack([1 - ones, ones])
    log_ind = np.log(single[np.arange(k), grid]).sum(1)
    pair, info = {}, {}
    for i, j in combinations(range(k), 2):
        count = np.bincount(2*records[:, i] + records[:, j], minlength=4)
        p = (count.reshape(2, 2) + .5) / (n + 2.)
        assert np.allclose(p.sum(1), single[i]) and np.allclose(p.sum(0), single[j])
        pair[i, j] = p
        info[i, j] = float((p * np.log(p / np.outer(single[i], single[j]))).sum())
    # Prim's algorithm with deterministic lexicographic tie breaking.
    seen, links = {0}, []
    log_tree = log_ind.copy()
    while len(seen) < k:
        i, j = min((ij for ij in info if (ij[0] in seen) != (ij[1] in seen)),
                   key=lambda ij: (-info[ij], ij))
        seen.update([i, j])
        links.append([i, j])
        factor = pair[i, j] / np.outer(single[i], single[j])
        log_tree += np.log(factor[grid[:, i], grid[:, j]])
    law = np.exp(np.column_stack([log_ind, log_tree]))
    assert np.isfinite(law).all() and np.all(law > 0)
    np.testing.assert_allclose(law.sum(0), 1., atol=1e-12, rtol=0)
    np.testing.assert_allclose(grid.T @ law, np.column_stack([ones, ones]), atol=1e-12, rtol=0)
    for i, j in links:
        recovered = np.bincount(2*grid[:, i] + grid[:, j], weights=law[:, 1], minlength=4)
        np.testing.assert_allclose(recovered, pair[i, j].ravel(), atol=1e-12, rtol=0)
    return law, links


def projection(masses, cols):
    """Exact triple histograms from binary parity moments via Walsh transform.

    Each column of masses is a law on the *open* bits in little-endian order.
    The transform at index b is E[(-1)^<b,X>]. Selecting the eight subset
    moments of a triple and inverting the 8-point transform gives its PMF.
    """
    x = masses.copy()
    stride = 1
    while stride < len(x):
        v = x.reshape(-1, 2, stride, x.shape[1])
        left, right = v[:, 0].copy(), v[:, 1].copy()
        v[:, 0], v[:, 1] = left + right, left - right
        stride *= 2
    bits = states(3)[:, ::-1].astype(int)  # same cell order as paired.hist
    masks = (1 << cols) @ bits.T
    h8 = 1. - 2.*((bits @ bits.T) % 2)
    p = (x[masks].transpose(2, 0, 1) @ h8) / 8.
    assert p.min() > -1e-12 and np.allclose(p.sum(2), 1.)
    return p


def distance(a, b):
    return .5 * np.abs(a - b).sum(-1).mean(-1)


def score(law, grid, edge, teacher, population):
    """Evaluate positive joint laws (one per column) on a shared binary grid."""
    assert law.ndim == 2 and len(law) == len(grid) and np.all(law > 0.)
    assert np.allclose(law.sum(0), 1., atol=1e-10, rtol=0)
    assert all((teacher[:, int(i)] == v).all() for i,v in edge["coarse"].items())
    ev, r = key(edge["coarse"]), edge["refinement_factor"]
    fixed, vals = map(list, zip(*ev))
    free = sorted(set(range(grid.shape[1])).difference(fixed))
    subset = (grid[:, fixed] == vals).all(1)
    local = grid[subset][:, free]
    assert np.array_equal(local, states(len(free)))
    parent = law[subset]
    parent /= parent.sum(0)
    bit = local[:, free.index(r)].astype(bool)
    w = parent[bit].sum(0)
    neg, pos = parent.copy(), parent.copy()
    neg[bit] = pos[~bit] = 0.
    neg /= neg.sum(0)
    pos /= pos.sum(0)
    ref = population[(population[:, fixed] == vals).all(1)]
    assert len(ref) == edge["support"] and abs(ref[:, r].mean()-edge["q_r1"]) < 1e-12
    # A conditional NLL scores the whole record given the parent, in nats.
    indices = [s[:, free] @ (1 << np.arange(len(free))) for s in (teacher, ref)]
    empirical = [np.bincount(idx, minlength=len(local))/len(idx) for idx in indices]
    nll = -np.array(empirical) @ np.log(parent)
    cols = np.array(list(combinations(range(len(free)), 3)))
    masses = np.column_stack([parent, neg, pos, *empirical])
    all_h = projection(masses, cols)
    p, a, b = np.split(all_h[:-2], 3)
    # Exact empirical targets and exact model conditionals, no simulated plans.
    teach, target = all_h[-2:]
    np.testing.assert_allclose(teach, hist(teacher[:, free], cols), atol=1e-12, rtol=0)
    assert np.all(distance(p, a + w[:, None, None]*(b-a)) < 1e-12)
    error, sep = abs(w-edge["q_r1"]), distance(a, b)
    lci = distance(p, a+edge["q_r1"]*(b-a))
    np.testing.assert_allclose(lci, error*sep, atol=1e-12, rtol=0)
    return np.column_stack([distance(p, teach), distance(p, target), error, sep, lci, nll.T])


def extract(root, folders):
    result = {}
    for d in DOMAINS:
        path = root / "repro" / ("results_v2" if d == "celeba" else "results_v2_" + d)
        edges, val, strict, _ = protocol(folders/d)
        ids = np.flatnonzero(strict).tolist()
        assert read(path/"edges_test.json") == edges
        assert read(path/"edges_validation.json") == read(folders/d/"edges_validation.json")
        attrs = read(folders/d/"attrs_selected.json")
        grid = states(len(attrs))
        n = 1000 if d == "celeba" else 500
        result[d] = {"ids": ids, "teacher_records_per_parent": n, "models": {}}
        for model in LLMS:
            m = (50 if model == "qwen3-8b" else 150) if d == "celeba" else 25
            prefix = f"llm_plans_{model}_"
            pool = checked_pool(path/(prefix+"validation.npz"), val, m, len(attrs), True)
            records = np.concatenate(list(pool.values()))
            law, tree = fit(records, grid)
            # Only evaluation has access to teacher test pools and benchmark labels.
            test = checked_pool(path/(prefix+"test.npz"), {key(edges[i]["coarse"]) for i in ids},
                                n, len(attrs), False)
            population = train(root, d, attrs)
            rows = np.array([score(law, grid, edges[i], test[key(edges[i]["coarse"])], population)
                             for i in ids])
            result[d]["models"][model] = {"records": len(records), "tree_links": tree,
                                           **{arm: rows[:, j].tolist() for j, arm in enumerate(ARMS)}}
            print(d, model, len(records), "validation records", len(rows), "pairs", flush=True)
    with gzip.open(SCORES, "wt") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))


def summarize(folders):
    with gzip.open(SCORES, "rt") as f:
        data = json.load(f)
    out = {}
    for d in DOMAINS:
        edges, val, strict, group = protocol(folders/d)
        ids = np.flatnonzero(strict).tolist()
        assert data[d]["ids"] == ids
        k = len(read(folders/d/"attrs_selected.json"))
        w = weights(group[strict])
        out[d] = {}
        for m in LLMS:
            saved = data[d]["models"][m]
            assert len(saved["tree_links"]) == k-1
            assert saved["records"] == len(val)*((50 if m == "qwen3-8b" else 150) if d == "celeba" else 25)
            rows = {arm: np.array(saved[arm]) for arm in ARMS}
            for x in rows.values():
                assert x.shape == (len(ids), len(METRICS))
                assert np.all(np.isfinite(x)) and np.all(x >= -1e-12)
                assert np.all(x[:, :5] <= 1+1e-12)
                assert np.allclose(x[:, 2] * x[:, 3], x[:, 4], atol=1e-12, rtol=0)
            # For a product law, only triples containing the refinement can change.
            assert np.allclose(rows["independent"][:, 3], [3/(k-len(edges[i]["coarse"])) for i in ids],
                               atol=1e-12, rtol=0)
            rows["delta"] = rows["tree"] - rows["independent"]
            out[d][m] = {arm: {metric: ci(v.mean(), w @ v) for metric, v in zip(METRICS, x.T)}
                         for arm, x in rows.items()}
            # Symmetric product rule for the tree-minus-product target gap.
            # Take the midpoints within each pair, never across requests.
            midpoint = .5 * (rows["tree"] + rows["independent"])
            terms = {"separation_term": midpoint[:, 2] * rows["delta"][:, 3],
                     "weight_term": midpoint[:, 3] * rows["delta"][:, 2]}
            np.testing.assert_allclose(sum(terms.values()), rows["delta"][:, 4], atol=1e-12, rtol=0)
            out[d][m]["delta"].update({name: ci(v.mean(), w @ v) for name, v in terms.items()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, default=Path(__file__).resolve().parents[1]/"code/protocol")
    ap.add_argument("--extract", type=Path)
    ap.add_argument("--output", type=Path, default=Path("trees.json"))
    args = ap.parse_args()
    if args.extract:
        extract(args.extract, args.protocol)
    args.output.write_text(json.dumps(summarize(args.protocol), indent=2, allow_nan=False) + "\n")
