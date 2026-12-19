"""Generate paired complete plans for five fitted expert pairs per setting.

    python analysis/fit_plans.py --fits MATCHED --out NEW --protocol code/protocol --workers 5

Requires the four panels/*_routes.npz files from seed_routes.py and the
paired CPU fits. Each output stores only ids and int32 plan codes, ordered
by fit seed, request, planner, method, stream and position. The first bit
is least significant. Methods are conditional, center, pooled. The three
streams are coarse, mix1 and mix2 in the original branch order.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import radius  # Limit each worker to one BLAS thread before importing NumPy.
import numpy as np
import compromise as line
import paired
from seed_routes import N, put
import trees


BASE = 2026121229
ORDER = ("sun", "cub", "awa2", "celeba")
METHODS = ("conditional", "center", "pooled")


def uniform(domain, planner, edge_id):
    """A new independent stream for each key, shared across methods and fit seeds."""
    key = [BASE, paired.DOMAINS.index(domain), paired.LLMS.index(planner), int(edge_id)]
    return np.stack([np.random.default_rng(key+[s]).random(N) for s in range(3)])


def events(edge, expansion):
    """The original expansion fixes the branches only in the two mixtures."""
    parent = trees.key(edge["coarse"])
    j = edge["refinement_factor"]
    assert j not in dict(parent)
    branch = (expansion[1:] >> j) & 1
    yield parent, np.arange(N)
    for v in (0, 1):
        yield tuple(sorted(parent + ((j, v),))), N + np.flatnonzero(branch == v)


def check(codes, edge, expansion, k):
    """Check every condition directly on the output codes, including the branch."""
    assert codes.shape[-2:] == (3, N)
    assert int(codes.min()) >= 0 and int(codes.max()) < (1 << k)
    for j, bit in trees.key(edge["coarse"]):
        assert np.all(((codes >> j) & 1) == bit)
    j = edge["refinement_factor"]
    assert np.all(((codes[..., 1:, :] ^ expansion[1:]) & (1 << j)) == 0)


def inverse(laws, eligible, u):
    """Inverse CDF in ascending plan-code order for each column of laws."""
    cdf = np.cumsum(laws[eligible], axis=0, dtype=np.float64)
    cdf /= cdf[-1]
    out = np.empty((len(u), laws.shape[1]), dtype=np.int32)
    for j, col in enumerate(cdf.T):
        ix = np.searchsorted(col, u, side="right")
        assert np.all(u < col[ix])
        assert np.all((ix == 0) | (u >= col[ix-1]))
        out[:, j] = eligible[ix]
    return out


def draw(domain, planner, edges, ids, expansion, k, laws):
    codes = np.arange(1 << k)
    out = np.full((5, len(ids), 3, 3, N), -1, dtype=np.int32)
    for i, edge_id in enumerate(ids):
        e, ref = edges[edge_id], expansion[i]
        u = uniform(domain, planner, edge_id).ravel()
        rows = np.full((3*N, 15), -1, dtype=np.int32)
        for event, pos in events(e, ref):
            assert np.all(rows[pos] == -1)
            eligible = line.indices(codes, event)
            rows[pos] = inverse(laws, eligible, u[pos])
        out[:, i] = rows.T.reshape(5, 3, 3, N)
        check(out[:, i], e, ref, k)
    return out


def task(job):
    domain, model, fits, folder, requests, edges, ids, expansion, k, reference = job
    cap = paired.read(folder/"capacity.json")["selected_C"]
    n = (50 if model == "qwen3-8b" else 150) if domain == "celeba" else 25
    grid = trees.states(k)
    assert np.array_equal(grid @ (1 << np.arange(k)), np.arange(len(grid)))
    a, b = line.fitted_laws(fits, domain, model, grid, n*len(requests), cap)
    problem = radius.Workload(k, requests)
    opt = [problem.solve(p, r) for p, r in zip(a.T, b.T)]
    assert len(opt) == len(reference) == 5
    for key in ("weight", "from_a", "from_b"):
        line.close(np.array([cert[key] for _, cert in opt]),
                   np.array([cert[key] for cert in reference]))
    q = np.column_stack([center for center, _ in opt])
    laws = np.stack([a, q, b], axis=2).reshape(len(grid), 15)
    assert np.all(laws > 0)
    line.close(laws.sum(axis=0), np.ones(15))
    plans = draw(domain, model, edges, ids, expansion, k, laws)
    print(domain, model, "verified 5 center weights and all inverse-CDF intervals", flush=True)
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=line.PROTOCOL)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--domain", choices=ORDER)
    args = parser.parse_args()
    panel = args.out/"panels"
    reference = radius.unpack(radius.FILE)
    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for domain in ([args.domain] if args.domain else ORDER):
            folder = args.protocol/domain
            edges, val, keep, _ = paired.protocol(folder)
            ids = np.flatnonzero(keep)
            k = len(paired.read(folder/"attrs_selected.json"))
            assert ids.tolist() == reference[domain]["ids"]
            with np.load(panel/f"{domain}_routes.npz") as f:
                assert np.array_equal(ids, f["ids"]) and int(f["k"]) == k
                x = f["x"]
            assert x.shape == (len(ids), 3, 4, 3, N) and N == 250
            assert x.dtype.kind in "iu"
            expansion = x[:, :, 0].copy()
            for i, edge_id in enumerate(ids):
                # Verify the branch against all original arms and all planners.
                check(x[i], edges[edge_id], expansion[i, 0], k)
            futures = []
            for mi, model in enumerate(paired.LLMS):
                target = reference[domain]["models"][model]["fits"]
                job = (domain, model, args.fits, folder, sorted(val), edges, ids,
                       expansion[:, mi], k, target)
                futures.append(pool.submit(task, job))
            jobs.append((domain, ids, futures))
        for domain, ids, futures in jobs:
            plans = np.stack([job.result() for job in futures], axis=2)
            assert plans.shape == (5, len(ids), 3, 3, 3, N) and plans.dtype == np.int32
            path = panel/f"{domain}_fitplans.npz"
            put(path, ids=ids, plans=plans)
            with np.load(path) as f:
                assert np.array_equal(f["ids"], ids) and np.array_equal(f["plans"], plans)
            print("Ready", path, plans.shape, flush=True)


if __name__ == "__main__":
    main()
