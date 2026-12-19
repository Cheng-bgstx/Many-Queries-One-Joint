"""Fit and audit a sampled compatible center in 40, 64 and 128 dimensions.

    python analysis/wide_center.py --protocol code/protocol --output wide_center.json
    python analysis/wide_center.py --protocol code/protocol --extract ROOT \
        --workers 3 --output wide_center.json

Use prepare_highdim.py to create ROOT. Offline replay uses only scalar
diagnostics and request-level KL estimates. Extraction replaces the score
archive. Times and Linux process high-water marks depend on the host.

The experts are fixed across Monte Carlo replicates. All training requests
specify one field. Test requests specify two fields and are independent of
the labels. The goal is to mimic two fitted laws, not predict true labels.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

import highdim as hd
from channel import save


FILE = Path(__file__).with_name("wide_center_scores.json.gz")
BASE = 20261212
ARMS = ("half", "prior", "center")
BUDGETS = (32, 256)
REPLICATES = 3
PER_SINGLETON = 256
TEST_N = 1024
RECHECK_N = 4096
EXPERT_SEED = 0


def workload(k):
    """Complementary cylinders cover every state exactly k times."""
    j = np.repeat(np.arange(k), 2)
    v = np.tile([0, 1], k)
    train = np.full((2*k, k), -1, dtype=np.int8)
    train[np.arange(2*k), j] = v
    # A uniform perfect matching independent of the annotation records.
    # Every field participates exactly once, with all four bit patterns.
    pairs = np.random.default_rng([BASE, k, 42]).permutation(k).reshape(-1, 2)
    test = np.full_like(train, -1)
    for i, pair in enumerate(pairs):
        test[4*i:4*i+4, pair] = [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert np.all((train >= 0).sum(1) == 1)
    assert np.all((test >= 0).sum(1) == 2)
    assert np.all((test >= 0).sum(0) == 4)
    assert len(np.unique(np.vstack((train, test)), axis=0)) == 4*k
    return train, test


def respondents(x, train):
    """Uniformly sample real training records conditional on each singleton."""
    rng = np.random.default_rng([BASE, x.shape[1], 31])
    ids = []
    for s in train:
        j, = np.flatnonzero(s >= 0)
        eligible = np.flatnonzero(x[:, j] == s[j])
        if not len(eligible):
            raise ValueError("A training singleton has zero support")
        ids.append(rng.choice(eligible, size=PER_SINGLETON, replace=True))
    ids = np.concatenate(ids)
    replies = x[ids]
    mask = np.repeat(train >= 0, PER_SINGLETON, axis=0)
    assert np.array_equal(replies[mask], np.repeat(train[train >= 0], PER_SINGLETON))
    return replies, mask, len(np.unique(ids))


def experts(root, domain, names):
    meta, x, *_ = hd.data(root, domain, names)
    k = hd.DIMS[domain]
    train, test = workload(k)
    replies, mask, unique = respondents(x, train)
    models = []
    times = {}
    for method in ("conditional", "pooled"):
        start = perf_counter()
        models.append(hd.fit(replies, mask, EXPERT_SEED, method))
        times[method] = perf_counter() - start
    # Descriptive count only. No support filtering or refitting.
    zero = 0
    for s in test:
        j = s >= 0
        zero += int(not np.any((x[:, j] == s[j]).all(axis=1)))
    info = dict(k=k, population_train_rows=meta["train"], train_requests=len(train),
                sampled_rows=len(replies), distinct_sampled_rows=unique,
                test_requests=len(test), zero_training_support=zero,
                expert_seconds=times)
    return models, train, test, info


def peak_mib():
    """Include the interpreter, numerical libraries, inputs and transient arrays."""
    import resource
    import sys
    scale = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def evaluate(centers, test, n, seed):
    import scalable as sc
    start = perf_counter()
    results = sc.evaluate_many(centers, test, n=n, seed=seed)
    elapsed = perf_counter() - start
    records = []
    for ev in results:
        r, se = np.asarray(ev["risks"]), np.asarray(ev["se"])
        ess, rse = np.asarray(ev["ess"]), np.asarray(ev["rse"])
        if not (r.shape == se.shape == (len(test), len(ARMS), 2) and
                ess.shape == rse.shape == (len(test),)):
            raise ValueError("Unexpected test output shapes")
        records.append(dict(risks=r.tolist(), se=se.tolist(), ess=ess.tolist(), rse=rse.tolist()))
    js, js_se = (np.asarray(results[0][key]) for key in ("js", "js_se"))
    assert all(np.array_equal(item["js"], js) for item in results)
    return dict(n=n, seconds=elapsed, rows=records, js=js.tolist(), js_se=js_se.tolist())



def prior_only(f, g, train, n, seed):
    """Standalone timing, including the shared sampling and likelihood work.

    Repeat the same draws, but skip the incidence operator, source fitting
    and dual solve. Match the pooled share returned by the combined call.
    """
    import scalable as sc
    from scipy.special import logsumexp
    f, g = sc._mixture(f), sc._mixture(g)
    rho = np.full(len(train), 1./len(train))
    zf, zg = [logsumexp(ex.parts(train), axis=1) for ex in (f, g)]
    x = np.concatenate([ex.sample(train, n, sc._rng(seed, 0, j))
                        for j, ex in enumerate((f, g))], axis=1).reshape(-1, train.shape[1])
    keep, inv = sc._unique(x)
    x = x[keep]
    return sc._prior(f.logmass(x), g.logmass(x), zf, zg, None, None, rho,
                     inv.reshape(len(train), 2*n))

def run(root, domain, names):
    import scalable as sc
    (f, g), train, test, info = experts(root, domain, names)
    k = info["k"]
    info["peak_after_experts_mib"] = peak_mib()
    centers, fits = [], []
    for n in BUDGETS:
        for i in range(REPLICATES):
            seed = [BASE, k, 103, n, i]
            start = perf_counter()
            c = sc.fit(f, g, train, n=n, seed=seed)
            elapsed = perf_counter() - start
            peak = peak_mib()
            start = perf_counter()
            prior = prior_only(f, g, train, n=n, seed=seed)
            elapsed_prior = perf_counter() - start
            np.testing.assert_allclose(prior, c.prior, atol=1.e-10, rtol=0.)
            diag = {key: np.asarray(v).item() for key, v in c.stats.items()
                    if np.isscalar(v)}
            centers.append(c)
            fits.append(dict(n=n, replicate=i, seconds=elapsed, prior_only_seconds=elapsed_prior,
                             peak_mib=peak,
                             prior_pooled=float(c.prior), weight_conditional=float(c.weight),
                             diagnostics=diag))
            print(domain, "n", n, "rep", i, "s", round(elapsed, 3), flush=True)
    # Both rounds are external to fitting and to one another. Within each
    # round use common random numbers for all arms, budgets and replicates.
    first = evaluate(centers, test, TEST_N, [BASE, k, 404])
    check = evaluate(centers, test, RECHECK_N, [BASE, k, 405])
    info["peak_after_evaluation_mib"] = peak_mib()
    print(domain, "test seconds", round(first["seconds"], 3), round(check["seconds"], 3), flush=True)
    return dict(info=info, fits=fits, primary=first, independent=check)


def summarize_evaluation(record, k, n):
    # max follows the request mean, and precedes the average across MC fits.
    rows = record["rows"]
    risks = np.array([v["risks"] for v in rows])
    se = np.array([v["se"] for v in rows])
    ess = np.array([v["ess"] for v in rows])
    rse = np.array([v["rse"] for v in rows])
    js, js_se = np.asarray(record["js"]), np.asarray(record["js_se"])
    assert js.shape == js_se.shape == (2*k,) and np.isfinite(js).all()
    assert np.isfinite(js_se).all() and (js_se >= 0).all()
    lower = float(js.mean())
    length = len(BUDGETS)*REPLICATES
    assert record["n"] == n and risks.shape == (length, 2*k, len(ARMS), 2)
    assert se.shape == risks.shape and np.isfinite(se).all() and (se >= 0).all()
    assert ess.shape == rse.shape == (length, 2*k)
    assert np.isfinite(risks).all() and np.isfinite(rse).all()
    assert (rse >= 0).all() and (ess > 0).all() and (ess <= 1+1.e-10).all()
    # This comparator does not depend on the fitted scalar or joint.
    np.testing.assert_allclose(risks[:, :, 0], np.broadcast_to(risks[0, :, 0], risks[:, :, 0].shape),
                               atol=1.e-11, rtol=0.)
    # Independent draws across requests. These SEs apply to the two
    # separate risk means, never to their maximum or paired difference.
    mean_se = np.sqrt(np.square(se).sum(axis=1)) / (2*k)
    means = risks.mean(axis=1)
    worst = means.max(axis=2)
    gap = worst[:, 2] - worst[:, 1]
    def block(ii):
        result = {}
        for j, name in enumerate(ARMS):
            result[name] = dict(mean_from_experts=means[ii, j].mean(0).tolist(),
                                max_mc_se_per_expert=mean_se[ii, j].max(0).tolist(),
                                mean_worst=float(worst[ii, j].mean()),
                                estimated_excess_over_js=float(worst[ii, j].mean()-lower),
                                worst_by_fit=worst[ii, j].tolist())
        result.update(center_minus_prior=float(gap[ii].mean()),
                      difference_by_fit=gap[ii].tolist(),
                      center_minus_half=float((worst[ii, 2]-worst[ii, 0]).mean()),
                      ess_min=float(ess[ii].min()), rse_max=float(rse[ii].max()))
        return result
    by_budget = {str(b): block(slice(j*REPLICATES, (j+1)*REPLICATES))
                 for j, b in enumerate(BUDGETS)}
    return dict(n=n, seconds=record["seconds"], by_budget=by_budget,
                js_half=lower, js_half_mc_se=float(np.linalg.norm(js_se)/(2*k))), worst


def summarize(data):
    output = dict(base_seed=BASE, budgets=BUDGETS, replicates=REPLICATES,
                  expert_seed=EXPERT_SEED, records_per_singleton=PER_SINGLETON,
                  mixture_components=hd.C, adam_steps=hd.STEPS,
                  units="Nats per joint answer. Worst denotes the larger of two mean KL estimates.",
                  sampling="Per expert and request. Separate test streams for numerators and normalizers.",
                  reference="The population JS at equal conditional weights lower-bounds minimax KL. Its estimate is noisy.",
                  timing="Combined fit includes the optimized prior. Prior-only timing repeats the same sampling separately.",
                  memory="Process high-water RSS including inputs, interpreter and libraries, MiB.",
                  domains={})
    assert data.keys() == hd.DIMS.keys()
    for d, k in hd.DIMS.items():
        item = data[d]
        info, fits = item["info"], item["fits"]
        assert info["k"] == k and info["train_requests"] == info["test_requests"] == 2*k
        assert 0 <= info["zero_training_support"] <= 2*k
        assert info["sampled_rows"] == 2*k*PER_SINGLETON
        assert 0 < info["distinct_sampled_rows"] <= info["population_train_rows"]
        assert [(f["n"], f["replicate"]) for f in fits] == [
            (n, i) for n in BUDGETS for i in range(REPLICATES)]
        assert all(0 <= f["prior_pooled"] <= 1 and 0 <= f["weight_conditional"] <= 1 for f in fits)
        first, a = summarize_evaluation(item["primary"], k, TEST_N)
        check, b = summarize_evaluation(item["independent"], k, RECHECK_N)
        change = b - a
        delta = change[:, 2] - change[:, 1]
        costs = {}
        for i, n in enumerate(BUDGETS):
            ii = slice(i*REPLICATES, (i+1)*REPLICATES)
            group = fits[ii]
            costs[str(n)] = dict(fit_draws=2*n*info["train_requests"],
                                 median_fit_seconds=float(np.median([f["seconds"] for f in group])),
                                 median_prior_only_seconds=float(np.median([f["prior_only_seconds"] for f in group])),
                                 peak_mib=max(f["peak_mib"] for f in group),
                                 max_abs_recheck_worst=float(np.abs(change[ii]).max()),
                                 max_abs_recheck_difference=float(np.abs(delta[ii]).max()))
        output["domains"][d] = dict(**info, fits=fits, primary=first, independent=check,
                                    costs=costs)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=FILE.parents[1]/"code/protocol")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extract", type=Path, help="Re-fit using prepare_highdim.py output")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    names = hd.check_protocol(args.protocol)
    if args.extract:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        # One domain per fresh interpreter makes the high-water marks local.
        data = {}
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 max_tasks_per_child=1) as pool:
            jobs = {d: pool.submit(run, args.extract, d, names) for d in hd.DIMS}
            for d, job in jobs.items():
                data[d] = job.result()
        summarize(data)
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        save(FILE, gzip.compress(raw, mtime=0))
    summary = summarize(json.loads(gzip.decompress(FILE.read_bytes())))
    save(args.output, (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
