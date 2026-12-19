"""A minimax choice of the pooled prior using only the fitting requests.

python analysis/compromise.py --protocol code/protocol --output out.json
python analysis/compromise.py --extract ../.. --fits "$RUN/matched" --output out.json

CPU study. Replay uses only NumPy, compromise_scores.json.gz, refit_scores.json.gz
and the request manifests. Reconstruct every bisection from its two KL values at
each step. Check the result against a separate evaluation by direct conditioning.
The stored scores contain no individual records or model weights.

A denotes the conditional fit, B the pooled fit. Their paired five seeds come
from the same reply pools. For each pair choose one prior p in (1-p)A+pB that
minimizes the larger of two fitting-workload KL divergences from A and B.
No teacher test replies, test labels or test requests enter this choice.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import paired
import trees
from channel import save

PROTOCOL = Path(__file__).resolve().parents[1]/"code/protocol"
FILE = Path(__file__).with_name("compromise_scores.json.gz")
REFERENCE = Path(__file__).with_name("refit_scores.json.gz")
SEEDS = tuple(range(5))
ARMS = ("conditional", "pooled", "half", "minimax")
KEYS = ("teacher_tv", "target_tv", "teacher_nll", "target_nll")
STATS = ("kl_from_conditional", "kl_from_pooled", "posterior_pooled")
SEED, STEPS, TOL = 20261212, 48, 1.e-10


def write(path, payload):
    """Use the shared fsync, readback and atomic-replace writer."""
    for attempt in range(4):
        try:
            save(path, payload)
            if path.read_bytes() != payload:
                raise OSError("Output verification failed")
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0., atol=TOL, equal_nan=False)
    return float(np.max(np.abs(a-b)))


def indices(codes, request):
    mask = sum(1 << i for i, _ in request)
    value = sum(v << i for i, v in request)
    return np.flatnonzero((codes & mask) == value)


def fitted_laws(fits, domain, model, x, count, capacity):
    """Enumerate the two frozen positive joints with no access to test data."""
    scores = [[], []]
    for seed in SEEDS:
        with np.load(fits/f"{domain}_{model}_seed{seed}.npz") as fit:
            assert fit["seed"] == seed and fit["records"] == count
            assert fit["steps"] == 4000 and fit["lr"] == .05
            for col, arm in zip(scores, ARMS[:2]):
                lp, w = fit[arm+"_log_pi"], fit[arm+"_logits"]
                assert w.shape == (capacity, x.shape[1]) and lp.shape == (capacity,)
                bias = lp - np.logaddexp(0., w).sum(1)
                law = np.concatenate([np.exp(block @ w.T + bias).sum(1)
                                      for block in np.array_split(x, len(x)//1024)])
                assert np.all(law > 0.)
                close(law.sum(), 1.)
                col.append(law)
    return tuple(np.column_stack(v) for v in scores)


def average_laws(a, b, codes, requests):
    """Uniform average of the conditionals, distinct from the unconditioned law."""
    mu, nu, ratios = np.zeros_like(a), np.zeros_like(b), []
    for request in requests:
        idx = indices(codes, request)
        p, q = a[idx], b[idx]
        pa, pb = p.sum(0), q.sum(0)
        mu[idx] += p/pa
        nu[idx] += q/pb
        ratios.append(np.log(pb)-np.log(pa))
    mu /= len(requests)
    nu /= len(requests)
    close(mu.sum(0), 1.)
    close(nu.sum(0), 1.)
    return mu, nu, np.stack(ratios)


def bisect(evaluate):
    """Parallel independent roots. Each column has its own increasing KL gap."""
    n = len(SEEDS)
    lo, hi = np.full(n, -64.), np.full(n, 64.)
    left, right = evaluate(lo), evaluate(hi)
    assert np.all(left[0] <= left[1]+TOL) and np.all(right[0] >= right[1]-TOL)
    for _ in range(STEPS):
        center = (lo+hi)/2
        da, db = evaluate(center)
        lo, hi = np.where(da < db, center, lo), np.where(da < db, hi, center)
    z = (lo+hi)/2
    risks = evaluate(z)
    close(risks[0], risks[1])
    return np.exp(-np.logaddexp(0., -z)), risks


def select(a, b, codes, requests):
    mu, nu, u = average_laws(a, b, codes, requests)
    v = np.log(b)-np.log(a)
    trace = []
    def evaluate(z):
        # Expand KL analytically. The normalizers only use fitting requests.
        # Using negative logits for B avoids subtracting nearly equal large terms.
        da = np.logaddexp(0., z+u).mean(0) - (mu*np.logaddexp(0., z+v)).sum(0)
        db = np.logaddexp(0., -z-u).mean(0) - (nu*np.logaddexp(0., -z-v)).sum(0)
        trace.append(np.stack((da, db)))
        return trace[-1]
    prior, _ = bisect(evaluate)
    assert np.all((prior > 0.) & (prior < 1.))
    return prior, np.stack(trace)


def kl(p, q):
    return np.sum(p*np.log(p/q), axis=0)


def condition(a, b, prior, idx):
    """Independent check with full conditional laws for one request."""
    x, y = a[idx], b[idx]
    pa, pb = x.sum(0), y.sum(0)
    p, q = x/pa, y/pb
    center = .5*(p+q)
    js = .5*(kl(p, center)+kl(q, center))
    values, laws = [], [p, q]
    for w in (.5, prior):
        joint = (1.-w)*x + w*y
        r = joint/joint.sum(0)
        beta = w*pb / ((1.-w)*pa + w*pb)
        close(r, (1.-beta)*p+beta*q)
        da, db = kl(p, r), kl(q, r)
        # The unconstrained midpoint is a lower bound for any compatible joint.
        close(.5*(da+db), js+kl(center, r))
        values.append(np.column_stack((da, db, beta)))
        laws.append(r)
    return np.stack(values), js, laws


def test_scores(idx, laws, test, target, edge, k):
    """Support order is little endian in the open attributes."""
    teacher = np.bincount(test @ (1 << np.arange(k)), minlength=len(target))[idx]
    pop = target[idx]
    assert teacher.sum() == len(test) and pop.sum() == edge["support"]
    refs = np.column_stack((teacher/teacher.sum(), pop/pop.sum()))
    p = np.column_stack(laws)
    close(p.sum(0), 1.)
    width = k-len(edge["coarse"])
    triples = np.asarray(list(combinations(range(width), 3)))
    h = trees.projection(np.column_stack((p, refs)), triples)
    nll = -np.log(p).T @ refs
    return np.column_stack((trees.distance(h[:-2], h[-2]), trees.distance(h[:-2], h[-1]),
                            nll)).reshape(len(ARMS), len(SEEDS), len(KEYS))


def evaluate(job):
    root, fits, protocol, domain, model, requests, edges, ids = job
    folder = root/"repro"/("results_v2" if domain == "celeba" else "results_v2_"+domain)
    attrs = paired.read(protocol/domain/"attrs_selected.json")
    k = len(attrs)
    x = trees.states(k)
    codes = np.arange(len(x))
    capacity = paired.read(protocol/domain/"capacity.json")["selected_C"]
    budget = (50 if model == "qwen3-8b" else 150) if domain == "celeba" else 25
    a, b = fitted_laws(fits, domain, model, x, len(requests)*budget, capacity)
    prior, trace = select(a, b, codes, requests)
    direct = [condition(a, b, prior, indices(codes, s))[:2] for s in requests]
    fit_risk, fit_js = (np.mean(values, axis=0) for values in zip(*direct))
    close(fit_risk[1, :, :2].T, trace[-1])
    close(fit_risk[0, :, :2].T, trace[2])  # first midpoint has prior 1/2

    # Only now evaluate the four pre-specified candidates on unseen parents.
    test = trees.checked_pool(folder/f"llm_plans_{model}_test.npz",
                              {trees.key(edges[i]["coarse"]) for i in ids},
                              1000 if domain == "celeba" else 500, k, False)
    pop = paired.train(root, domain, attrs)
    target = np.bincount(pop @ (1 << np.arange(k)), minlength=len(x))
    rows, risks, js = [], [], []
    for i in ids:
        edge = edges[i]
        request = trees.key(edge["coarse"])
        idx = indices(codes, request)
        v, bound, laws = condition(a, b, prior, idx)
        risks.append(v)
        js.append(bound)
        rows.append(test_scores(idx, laws, test[request], target, edge, k))
    scores = np.stack(rows)
    block = dict(trace=trace.tolist(), prior=prior.tolist(), fit_risks=fit_risk.tolist(),
                 fit_js=fit_js.tolist(), test_risks=np.mean(risks, axis=0).tolist(),
                 test_js=np.mean(js, axis=0).tolist(), per_seed=scores.mean(0).tolist(),
                 scores=scores[:, 2:].mean(2).tolist())
    print(domain, model, "pooled prior", np.round(prior, 4), flush=True)
    return domain, model, block, scores[:, :2]


def reference_scores(record):
    return np.stack([np.asarray(record[arm])[:, :, [0, 1, 5, 6]]
                     for arm in ARMS[:2]]).transpose(2, 0, 1, 3)


def extract(root, fits, protocol, workers, baseline):
    jobs, domains = [], {}
    for domain in paired.DOMAINS:
        edges, val, keep, _ = paired.protocol(protocol/domain)
        ids = np.flatnonzero(keep).tolist()
        assert ids == baseline[domain]["ids"]
        folder = root/"repro"/("results_v2" if domain == "celeba" else "results_v2_"+domain)
        assert paired.read(folder/"edges_test.json") == edges
        assert paired.read(folder/"edges_validation.json") == paired.read(protocol/domain/"edges_validation.json")
        domains[domain] = dict(ids=ids, requests=len(val), models={})
        jobs.extend((root, fits, protocol, domain, model, sorted(val), edges, ids)
                    for model in paired.LLMS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for d, model, item, direct in pool.map(evaluate, jobs):
            ref = reference_scores(baseline[d]["models"][model])
            item["max_reference_error"] = close(direct, ref)
            domains[d]["models"][model] = item
    return dict(arms=ARMS, metrics=KEYS, seeds=SEEDS, domains=domains)

def replay(item):
    """Certify a solution by monotonicity, independently of the solver path."""
    trace = np.asarray(item["trace"])
    assert trace.shape == (STEPS+3, 2, len(SEEDS)) and np.isfinite(trace).all()
    steps = iter(trace)
    visited = []
    def recall(z):
        visited.append(z.copy())
        return next(steps)
    prior, fitted = bisect(recall)
    order = np.argsort(np.stack(visited), axis=0)
    ordered = np.take_along_axis(trace, order[:, None, :], axis=0)
    assert np.min(np.diff(ordered[:, 0], axis=0)) >= -TOL
    assert np.max(np.diff(ordered[:, 1], axis=0)) <= TOL
    close(prior, np.asarray(item["prior"]))
    fit = np.asarray(item["fit_risks"])
    test = np.asarray(item["test_risks"])
    js = np.stack([item["fit_js"], item["test_js"]])
    assert fit.shape == test.shape == (2, len(SEEDS), len(STATS))
    assert js.shape == (2, len(SEEDS)) and js.min() >= -TOL
    error = max(close(fit[0, :, :2].T, trace[2]), close(fit[1, :, :2].T, fitted))
    both = np.stack([fit, test])
    assert np.isfinite(both).all() and both.min() >= -TOL and both[:, :, :, 2].max() <= 1.+TOL
    assert np.min(both[:, :, :, :2].mean(3) - js[:, None, :]) >= -TOL
    assert np.max(fit[1, :, :2].max(1) - fit[0, :, :2].max(1)) <= TOL
    gap = np.abs(fit[1, :, 0]-fit[1, :, 1])
    assert gap.max() <= TOL
    return prior, both, js, error, gap


def risk_summary(risk, js):
    """Maximize over the two proxies within each fit before averaging."""
    result = dict(js_lower_bound=float(js.mean()))
    worst = risk[:, :, :2].max(2)
    for arm, rows, values in zip(ARMS[2:], risk, worst):
        stats = dict(zip(STATS, rows.mean(0).tolist()))
        stats.update(worst=float(values.mean()), upper_gap_to_unrestricted=float((values-js).mean()))
        result[arm] = stats
    result["smaller_than_half"] = int(np.sum(worst[1] < worst[0]))
    return result


def summarize(protocol, data, baseline):
    assert tuple(data["arms"]) == ARMS and tuple(data["metrics"]) == KEYS
    assert tuple(data["seeds"]) == SEEDS
    rng = np.random.default_rng(SEED)
    point = np.zeros((len(ARMS), len(KEYS)))
    draws = np.zeros((paired.B,)+point.shape)
    errors, profiles, settings, per_seed = [], [], {}, []
    for d in paired.DOMAINS:
        _, val, keep, groups = paired.protocol(protocol/d)
        ids = np.flatnonzero(keep).tolist()
        block = data["domains"][d]
        assert ids == block["ids"] == baseline[d]["ids"] and len(val) == block["requests"]
        by_model = []
        settings[d] = {}
        for m in paired.LLMS:
            item = block["models"][m]
            prior, risk, js, error, gap = replay(item)
            profiles.append((prior, risk, js))
            base = reference_scores(baseline[d]["models"][m]).mean(2)
            x = np.concatenate((base, np.asarray(item["scores"])), axis=1)
            assert x.shape == (len(ids), len(ARMS), len(KEYS)) and np.isfinite(x).all()
            assert np.min(x) >= -TOL and x[:, :, :2].max() <= 1.+TOL
            scores = np.asarray(item["per_seed"])
            assert scores.shape == (len(ARMS), len(SEEDS), len(KEYS))
            per_seed.append(scores)
            check = close(x.mean(0), scores.mean(1))
            errors.append((item["max_reference_error"], error, gap.max(), check))
            by_model.append(x)
            settings[d][m] = dict(prior=prior.tolist(), fit=risk_summary(risk[0], js[0]),
                                  test=risk_summary(risk[1], js[1]),
                                  scores={a:dict(zip(KEYS, z.tolist())) for a, z in zip(ARMS, x.mean(0))})
        # Average over planners and seeds first. Resample disjoint request
        # components jointly across arms, independently for each domain.
        rows = np.mean(by_model, axis=0)
        clusters, inv = np.unique(groups[keep], return_inverse=True)
        k = len(clusters)
        w = rng.multinomial(k, np.full(k, 1./k), size=paired.B)[:, inv]
        w = w/w.sum(1, keepdims=True)
        point += rows.mean(0)/len(paired.DOMAINS)
        draws += (w @ rows.reshape(len(rows), -1)).reshape(draws.shape)/len(paired.DOMAINS)
    prior = np.concatenate([v[0] for v in profiles])
    risk = np.concatenate([v[1] for v in profiles], axis=2)
    js = np.concatenate([v[2] for v in profiles], axis=1)
    # Twelve pre-specified contrasts, four metrics against each comparator.
    delta, boot = point[-1]-point[:-1], draws[:, -1:, :]-draws[:, :-1, :]
    scale = boot.std(0, ddof=1)
    assert scale.min() > 0
    maximum = np.max(np.abs((boot-delta)/scale), axis=(1, 2))
    critical = float(np.quantile(maximum, .95, method="higher"))
    band = np.stack((delta, delta-critical*scale, delta+critical*scale), axis=2)
    tests = {a:dict(zip(KEYS, z.tolist())) for a, z in zip(ARMS[:-1], band)}
    scores = np.concatenate(per_seed, axis=1)
    lower = {a:dict(zip(KEYS, (scores[-1] < values).sum(0).tolist()))
             for a, values in zip(ARMS[:-1], scores[:-1])}
    checks = np.max(errors, axis=0)
    assert checks.max() <= TOL
    return dict(direction="minimax minus named comparator", replicates=paired.B,
                comparisons=delta.size, seed=SEED, critical=critical, fits=len(prior),
                pooled_prior=dict(min=float(prior.min()), mean=float(prior.mean()),
                                  median=float(np.median(prior)), max=float(prior.max())),
                fit=risk_summary(risk[0], js[0]), test=risk_summary(risk[1], js[1]),
                mean={a:dict(zip(KEYS, z.tolist())) for a, z in zip(ARMS, point)},
                lower_per_fit=lower, simultaneous=tests, checks=dict(zip(("refit_nll_tv", "direct_vs_bisection",
                "max_kl_imbalance", "seed_averages"), checks.tolist())), settings=settings)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, default=PROTOCOL)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--extract", type=Path)
    cli.add_argument("--fits", type=Path)
    cli.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = cli.parse_args()
    if bool(args.extract) != bool(args.fits):
        cli.error("--extract and --fits must be used together")
    baseline = json.loads(gzip.decompress(REFERENCE.read_bytes()))
    if args.extract:
        raw = extract(args.extract, args.fits, args.protocol, args.workers, baseline)
        blob = gzip.compress(json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    else:
        blob = FILE.read_bytes()
    result = summarize(args.protocol, json.loads(gzip.decompress(blob)), baseline)
    if args.extract:
        write(FILE, blob)
    write(args.output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    print(json.dumps({k:v for k,v in result.items() if k != "settings"}, indent=2))
