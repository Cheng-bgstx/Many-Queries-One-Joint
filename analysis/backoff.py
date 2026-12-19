"""Plan-only sensitivity of projective fits to a fixed Chow–Liu component.

python analysis/backoff.py --protocol code/protocol --output backoff.json
python analysis/backoff.py --extract ../.. --fits ../../runs/20261212_aaai_revision/matched --protocol code/protocol --output backoff.json

The primary tree fraction is 0.10. The remaining two fractions are sensitivity
checks. No weights are estimated on the evaluation requests. Requires only NumPy,
the other analysis scripts, and the released scalar files for replay.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

from paired import DOMAINS, LLMS, ci, protocol, read, train, weights
from trees import METRICS, SCORES as TREE_FILE, checked_pool, fit, key, score, states
import numpy as np


FILE = Path(__file__).with_name("backoff_scores.json.gz")
REFITS = Path(__file__).with_name("refit_scores.json.gz")
SEEDS = tuple(range(5))
ALPHAS = (0.01, 0.10, 0.50)
LABELS = tuple(f"{a:.2f}" for a in ALPHAS)
EXTRAS = ("posterior", "unseen_target_nll", "seen_target_nll", "unseen_teacher_nll", "seen_teacher_nll")


def saved_joint(path, grid, seed, count, capacity):
    with np.load(path) as fit_data:
        assert int(fit_data["seed"]) == seed and int(fit_data["records"]) == count
        assert int(fit_data["steps"]) == 4000 and fit_data["lr"] == .05
        lp, b = fit_data["conditional_log_pi"], fit_data["conditional_logits"]
        assert b.shape == (capacity, grid.shape[1])
    offsets = lp - np.logaddexp(0., b).sum(1)
    # Evaluate all 2**K states. Block the state axis to cap memory usage.
    law = np.concatenate([np.exp(block @ b.T + offsets).sum(1)
                          for block in np.array_split(grid, len(grid)//1024)])
    assert np.all(law > 0.) and abs(law.sum()-1.) < 1e-10
    return law


def diagnostics(laws, grid, edge, teacher, target_count, unseen):
    """Decompose the NLL by whether a complete state occurs in the validation replies.

    Each contribution includes its empirical frequency. Their sum is the full
    conditional NLL, even for requests with no observations in one group.
    """
    cols, vals = zip(*key(edge["coarse"]))
    idx = np.flatnonzero((grid[:, cols] == vals).all(1))
    tr = target_count[idx]
    te = np.bincount(teacher @ (1 << np.arange(grid.shape[1])), minlength=len(grid))[idx]
    assert te.sum() == len(teacher) and tr.sum() == edge["support"]
    marginal = laws[idx].sum(0)
    p = laws[idx] / marginal
    present = ~unseen[idx]
    fractions = np.vstack([tr / tr.sum(), te / te.sum()])
    counts = (fractions[:, None, :] * np.stack([~present, present])).reshape(4, -1)
    contributions = -np.log(p).T @ counts.T
    # Posterior of the tree varies with the parent request and the seed.
    n = len(SEEDS)
    prior = np.r_[np.zeros(n), 1., np.repeat(ALPHAS, n)]
    posterior = prior * marginal[n] / marginal
    assert np.all((posterior >= 0) & (posterior <= 1.))
    for j in range(len(ALPHAS)):
        sl = slice(n+1+j*n, n+1+(j+1)*n)
        np.testing.assert_allclose(p[:, sl], p[:, :n]*(1.-posterior[sl]) +
                                   p[:, n, None]*posterior[sl], atol=1e-11, rtol=0)
    return np.column_stack([posterior, contributions]), fractions @ unseen[idx]


def evaluate(job):
    root, fits, manifest, dom, model, edges, val, ids = job
    folder = root / "repro" / ("results_v2" if dom == "celeba" else "results_v2_"+dom)
    attrs = read(manifest/dom/"attrs_selected.json")
    capacity = read(manifest/dom/"capacity.json")["selected_C"]
    k = len(attrs)
    grid = states(k)
    m = (50 if model == "qwen3-8b" else 150) if dom == "celeba" else 25
    prefix = f"llm_plans_{model}_"
    pool = checked_pool(folder/(prefix+"validation.npz"), val, m, k, True)
    records = np.concatenate(list(pool.values()))
    unseen = np.bincount(records @ (1 << np.arange(k)), minlength=len(grid)) == 0
    tree = fit(records, grid)[0][:, 1:2]
    conditional = np.column_stack([saved_joint(fits/f"{dom}_{model}_seed{seed}.npz",
                                               grid, seed, len(records), capacity) for seed in SEEDS])
    # Mixing at the level of joint probabilities precedes all conditioning.
    laws = np.column_stack([conditional, tree, *[(1-a)*conditional + a*tree for a in ALPHAS]])
    test = checked_pool(folder/(prefix+"test.npz"), {key(edges[i]["coarse"]) for i in ids},
                        1000 if dom == "celeba" else 500, k, False)
    population = train(root, dom, attrs)
    target_count = np.bincount(population @ (1 << np.arange(k)), minlength=len(grid))
    rows, prevalence = [], []
    for i in ids:
        edge = edges[i]
        teacher = test[key(edge["coarse"])]
        metrics = score(laws, grid, edge, teacher, population)
        extra, freq = diagnostics(laws, grid, edge, teacher, target_count, unseen)
        np.testing.assert_allclose(extra[:, 1:3].sum(1), metrics[:, 6], atol=1e-11, rtol=0)
        np.testing.assert_allclose(extra[:, 3:5].sum(1), metrics[:, 5], atol=1e-11, rtol=0)
        rows.append(np.column_stack([metrics, extra]))
        prevalence.append(freq)
    rows = np.stack(rows)
    print("Scored", dom, model, "pairs", len(ids), flush=True)
    return (dom, model, rows, np.array(prevalence))


def references():
    with gzip.open(REFITS, "rt") as f:
        refits = json.load(f)
    with gzip.open(TREE_FILE, "rt") as f:
        trees = json.load(f)
    return refits, trees


def collect(root, fits, manifest, workers):
    refits, trees = references()
    jobs, data = [], {}
    for dom in DOMAINS:
        edges, val, keep, _ = protocol(manifest/dom)
        ids = np.flatnonzero(keep).tolist()
        folder = root / "repro" / ("results_v2" if dom == "celeba" else "results_v2_"+dom)
        assert read(folder/"edges_test.json") == edges
        assert read(folder/"edges_validation.json") == read(manifest/dom/"edges_validation.json")
        assert refits[dom]["ids"] == trees[dom]["ids"] == ids
        data[dom] = {"ids": ids, "models": {}}
        jobs.extend((root, fits, manifest, dom, m, edges, val, ids) for m in LLMS)
    n, dim = len(SEEDS), len(METRICS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for d, m, x, freq in pool.map(evaluate, jobs):
            ref = np.array(refits[d]["models"][m]["conditional"]).transpose(1,0,2)
            tree = np.array(trees[d]["models"][m]["tree"])
            np.testing.assert_allclose(x[:, :n, :dim], ref, atol=1e-10, rtol=0)
            np.testing.assert_allclose(x[:, n, :dim], tree, atol=1e-10, rtol=0)
            rows = {"conditional": x[:, :n].mean(1), "tree": x[:, n]}
            for j, label in enumerate(LABELS):
                rows[label] = x[:, n+1+j*n:n+1+(j+1)*n].mean(1)
            data[d]["models"][m] = {
                "max_refit_error": float(np.abs(x[:, :n, :dim]-ref).max()),
                "max_tree_error": float(np.abs(x[:, n, :dim]-tree).max()),
                "unseen_fraction": freq.tolist(),
                **{k: v.tolist() for k,v in rows.items()}}
    return data


def summarize(data, manifest):
    refits, trees = references()
    result = {}
    metrics = METRICS + EXTRAS
    for dom in DOMAINS:
        _, _, keep, group = protocol(manifest/dom)
        ids = np.flatnonzero(keep).tolist()
        assert ids == data[dom]["ids"] == refits[dom]["ids"] == trees[dom]["ids"]
        w = weights(group[keep])
        result[dom] = {}
        for m in LLMS:
            obj = data[dom]["models"][m]
            freq = np.array(obj["unseen_fraction"])
            assert freq.shape == (len(ids),2) and ((0 <= freq) & (freq <= 1)).all()
            out = {"unseen": {k: ci(x.mean(), w @ x) for k,x in zip(("target","teacher"),freq.T)},
                   "max_refit_error": obj["max_refit_error"], "max_tree_error": obj["max_tree_error"]}
            assert max(out["max_refit_error"], out["max_tree_error"]) < 1e-10
            rows = {arm: np.array(obj[arm]) for arm in ("conditional", "tree", *LABELS)}
            for x in rows.values():
                assert x.shape == (len(ids), len(metrics)) and np.isfinite(x).all()
                assert x.min() >= -1e-12 and x[:, :5].max() <= 1.+1e-12
                np.testing.assert_allclose(x[:,8:10].sum(1), x[:,6], atol=1e-11, rtol=0)
                np.testing.assert_allclose(x[:,10:12].sum(1), x[:,5], atol=1e-11, rtol=0)
            ref = np.array(refits[dom]["models"][m]["conditional"]).mean(0)
            tree = np.array(trees[dom]["models"][m]["tree"])
            np.testing.assert_allclose(rows["conditional"][:, :len(METRICS)], ref, atol=1e-10, rtol=0)
            np.testing.assert_allclose(rows["tree"][:, :len(METRICS)], tree, atol=1e-10, rtol=0)
            for label in LABELS:
                rows["delta_"+label] = rows[label] - rows["conditional"]
            for arm, x in rows.items():
                draws = w @ x
                out[arm] = {name: ci(v.mean(), b) for name,v,b in zip(metrics,x.T,draws.T)}
                if arm == "delta_0.10":
                    out["simultaneous"] = {k:ci(x[:, j].mean(),draws[:, j],.05/12)
                                           for j,k in enumerate(METRICS) if k == "target_nll"}
            result[dom][m] = out
    return result


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, default=Path(__file__).resolve().parents[1]/"code/protocol")
    ap.add_argument("--extract", type=Path)
    ap.add_argument("--fits", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.extract:
        if not args.fits:
            ap.error("--extract requires --fits with matched refits")
        raw = collect(args.extract, args.fits, args.protocol, args.workers)
        with gzip.open(FILE, "wt") as f:
            json.dump(raw, f, allow_nan=False, separators=(",",":"))
    with gzip.open(FILE, "rt") as f:
        report = summarize(json.load(f), args.protocol)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

