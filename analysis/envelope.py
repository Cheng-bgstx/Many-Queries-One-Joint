"""Pointwise maxima versus sums of two weighted plan laws, evaluated at fixed weights.

python analysis/envelope.py --protocol code/protocol --output out.json
python analysis/envelope.py --extract ../.. --fits "$RUN/matched" --output out.json

Exploratory CPU analysis. Default replay uses NumPy, envelope_scores.json.gz,
backoff_scores.json.gz and the released protocol. Extraction uses the same
five conditional mixture fits, planner samples and tree as backoff.py.
The bootstrap covers all twelve comparisons within this separate experiment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import combinations
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import backoff
from channel import save
import paired
import trees

ROOT = Path(__file__).resolve().parents[1] / "code/protocol"
FILE = Path(__file__).with_name("envelope_scores.json.gz")
LABELS, ALPHAS, SEEDS = backoff.LABELS, backoff.ALPHAS, backoff.SEEDS
KEYS = ("teacher_tv", "target_tv", "teacher_nll", "target_nll")
BASE_COLS = [trees.METRICS.index(k) for k in ("teacher", "fidelity", *KEYS[2:])]
EXTRAS = ("envelope_regret", "sum_regret", "unseen_target_delta", "unseen_teacher_delta")
SEED = 20261212
TOL = 1.e-10


def close(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0, equal_nan=False)
    return float(np.max(np.abs(a-b)))


def score(edge, grid, sums, maxima, envelope, tree, test, target, unseen):
    """Evaluate all alphas and seeds together on the same parent request."""
    cols, vals = zip(*trees.key(edge["coarse"]))
    allowed = (grid[:, cols] == vals).all(1)
    width = grid.shape[1] - len(cols)
    assert allowed.sum() == 2**width
    t = np.bincount(test @ (1 << np.arange(grid.shape[1])), minlength=len(grid))[allowed]
    u = target[allowed]
    assert t.sum() == len(test) and u.sum() == edge["support"]
    refs = np.stack([t / t.sum(), u / u.sum()], axis=1)
    flags = unseen[allowed]
    m, e = sums[allowed], maxima[allowed]
    p = m / m.sum(0)
    r = envelope[allowed]
    r /= r.sum(0)
    close(r, e / e.sum(0))
    # The two expert probabilities include the sum model's posterior shares.
    beta = np.repeat(ALPHAS, len(SEEDS)) * tree[allowed].sum() / m.sum(0)
    weighted_tree = tree[allowed, None] / tree[allowed].sum() * beta
    oracle = e / m.sum(0)
    close(oracle, np.maximum(weighted_tree, p - weighted_tree))
    log_z = np.log(e.sum(0) / m.sum(0))
    # The normalized envelope has constant pointwise regret on every allowed cell.
    close(np.log(oracle/r), log_z[None, :] + np.zeros_like(r))
    regret_sum = np.log((oracle/p).max(0))
    assert np.all(log_z <= regret_sum + TOL) and np.max(regret_sum) <= TOL
    assert np.min(log_z) >= -np.log(2.)-TOL

    # Triple TV and complete-record NLL for both references.
    triples = np.asarray(list(combinations(range(width), 3)))
    h = trees.projection(np.column_stack((p, r, refs)), triples)
    model, teacher, population = h[:-2], h[-2], h[-1]
    nll = -np.log(np.column_stack((p, r))).T @ refs
    values = np.column_stack([trees.distance(model, teacher),
                              trees.distance(model, population), nll])
    base, enveloped = np.split(values, 2)
    # Record-level identity for the log-loss difference under any reference.
    delta = log_z + np.log(m/e)
    close(enveloped[:, 2:] - base[:, 2:], delta.T @ refs)
    absent = delta[flags].T @ refs[flags]
    extra = np.column_stack((log_z, regret_sum, absent[:, 1], absent[:, 0]))
    packed = np.column_stack((enveloped, extra))
    # Average scores over seeds after all nonlinear calculations.
    return tuple(z.reshape(len(ALPHAS), len(SEEDS), -1).mean(1) for z in (base, packed))


def evaluate(job):
    root, fits, protocol, domain, model, edges, val, ids = job
    folder = root/"repro"/("results_v2" if domain == "celeba" else "results_v2_"+domain)
    attrs = paired.read(protocol/domain/"attrs_selected.json")
    capacity = paired.read(protocol/domain/"capacity.json")["selected_C"]
    k = len(attrs)
    grid = trees.states(k)
    path = f"llm_plans_{model}_"
    m = (50 if model == "qwen3-8b" else 150) if domain == "celeba" else 25
    pool = trees.checked_pool(folder/(path+"validation.npz"), val, m, k, True)
    records = np.concatenate(list(pool.values()))
    unseen = np.bincount(records @ (1 << np.arange(k)), minlength=len(grid)) == 0
    tree = trees.fit(records, grid)[0][:, 1]
    q = np.column_stack([backoff.saved_joint(fits/f"{domain}_{model}_seed{s}.npz",
                         grid, s, len(records), capacity) for s in SEEDS])
    # Normalize once on the complete cube. No test data enter either joint.
    sums = np.column_stack([(1.-a)*q + a*tree[:, None] for a in ALPHAS])
    maxima = np.column_stack([np.maximum((1.-a)*q, a*tree[:, None]) for a in ALPHAS])
    envelope = maxima / maxima.sum(0)
    close(sums.sum(0), 1.)
    close(envelope.sum(0), 1.)
    assert np.all(envelope > 0.)
    draws = 1000 if domain == "celeba" else 500
    test = trees.checked_pool(folder/(path+"test.npz"),
                              {trees.key(edges[i]["coarse"]) for i in ids}, draws, k, False)
    pop = paired.train(root, domain, attrs)
    target = np.bincount(pop @ (1 << np.arange(k)), minlength=len(grid))
    rows = [score(edges[i], grid, sums, maxima, envelope, tree,
                  test[trees.key(edges[i]["coarse"])], target, unseen) for i in ids]
    print(domain, model, "parents", len(ids), flush=True)
    return domain, model, *(np.stack(group) for group in zip(*rows))


def sum_scores(baseline, domain, model):
    group = baseline[domain]["models"][model]
    return np.stack([np.asarray(group[label])[:, BASE_COLS] for label in LABELS], axis=1)


def extract(root, fits, protocol, workers, baseline):
    jobs, out = [], {}
    for domain in paired.DOMAINS:
        edges, val, keep, _ = paired.protocol(protocol/domain)
        ids = np.flatnonzero(keep).tolist()
        folder = root/"repro"/("results_v2" if domain == "celeba" else "results_v2_"+domain)
        assert paired.read(folder/"edges_test.json") == edges
        assert paired.read(folder/"edges_validation.json") == paired.read(protocol/domain/"edges_validation.json")
        assert baseline[domain]["ids"] == ids
        out[domain] = dict(ids=ids, models={})
        jobs.extend((root, fits, protocol, domain, model, edges, val, ids)
                    for model in paired.LLMS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for d, m, base, rows in pool.map(evaluate, jobs):
            # Compare every newly computed sum score with the original analysis.
            error = close(base, sum_scores(baseline, d, m))
            out[d]["models"][m] = dict(max_sum_error=error, scores=rows.tolist())
    return dict(alphas=LABELS, seeds=SEEDS, columns=KEYS+EXTRAS, domains=out)


def validate(sum_model, env, n):
    assert sum_model.shape == (n, len(LABELS), len(KEYS))
    assert env.shape == (n, len(LABELS), len(KEYS)+len(EXTRAS))
    for z in (sum_model, env):
        assert np.isfinite(z).all() and z[:, :, :4].min() >= -TOL
        assert z[:, :, :2].max() <= 1.+TOL
    log_z, regret_sum = env[:, :, 4], env[:, :, 5]
    assert log_z.min() >= -np.log(2.)-TOL and regret_sum.max() <= TOL
    assert np.all(log_z <= regret_sum+TOL)
    # The upper and lower bounds remain valid after averaging paired seeds.
    loss = env[:, :, 2:4] - sum_model[:, :, 2:4] - log_z[:, :, None]
    assert loss.min() >= -TOL and loss.max() <= np.log(2.)+TOL


def summarize(protocol, data, baseline):
    assert tuple(data["alphas"]) == LABELS and tuple(data["seeds"]) == SEEDS
    assert tuple(data["columns"]) == KEYS + EXTRAS
    rng = np.random.default_rng(SEED)
    shape = (len(LABELS), 2*len(KEYS) + len(EXTRAS))
    samples = np.zeros((paired.B,)+shape)
    point = np.zeros(shape)
    max_error, settings = 0., {}
    for d in paired.DOMAINS:
        _, _, keep, groups = paired.protocol(protocol/d)
        ids = np.flatnonzero(keep).tolist()
        block = data["domains"][d]
        assert ids == block["ids"] == baseline[d]["ids"]
        rows = []
        settings[d] = {}
        for model in paired.LLMS:
            obj = block["models"][model]
            s, e = sum_scores(baseline, d, model), np.asarray(obj["scores"])
            validate(s, e, len(ids))
            max_error = max(max_error, obj["max_sum_error"])
            # Metrics in the same order for sums, envelopes, and differences.
            settings[d][model] = {a:dict(zip(KEYS, row.tolist())) for a, row in
                                  zip(LABELS, (e[:, :, :4]-s).mean(0))}
            rows.append(np.concatenate((s, e), axis=2))
        # Within each domain, resample components once for every planner,
        # alpha, method and outcome. Draw independently across domains.
        x = np.mean(rows, axis=0)
        clusters, inv = np.unique(groups[keep], return_inverse=True)
        k = len(clusters)
        w = rng.multinomial(k, np.full(k, 1./k), size=paired.B)[:, inv]
        w = w/w.sum(1, keepdims=True)
        point += x.mean(0)/len(paired.DOMAINS)
        samples += (w @ x.reshape(len(x), -1)).reshape(samples.shape)/len(paired.DOMAINS)
    assert max_error < TOL
    # Shared maximum of the absolute centered, standardized paired changes
    # over all 3 x 4 contrasts. This is a separate family from Table 2.
    delta = point[:, 4:8] - point[:, :4]
    boot = samples[:, :, 4:8] - samples[:, :, :4]
    scale = boot.std(0, ddof=1)
    assert scale.min() > 0
    max_t = np.max(np.abs((boot-delta)/scale), axis=(1, 2))
    critical = float(np.quantile(max_t, .95, method="higher"))
    results = {}
    for i, label in enumerate(LABELS):
        def intervals(cols, keys):
            return {key: paired.ci(v, w) for key, v, w in
                    zip(keys, point[i, cols], samples[:, i, cols].T)}
        change = np.stack((delta[i], delta[i]-critical*scale[i], delta[i]+critical*scale[i]), axis=1)
        results[label] = dict(weighted_sum=intervals(slice(0, 4), KEYS),
                              envelope=intervals(slice(4, 8), KEYS),
                              diagnostics=intervals(slice(8, None), EXTRAS),
                              delta={k:paired.ci(v, w) for k, v, w in zip(KEYS, delta[i], boot[:, i].T)},
                              simultaneous=dict(zip(KEYS, change.tolist())))
    return dict(direction="envelope minus weighted sum", references="teacher and training labels",
                intervals="mean, lower, upper at 95 percent", seed=SEED, replicates=paired.B,
                comparisons=delta.size, critical=critical, max_sum_error=max_error,
                mean=results, setting_deltas=settings)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, default=ROOT)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--extract", type=Path)
    cli.add_argument("--fits", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    if bool(args.extract) != bool(args.fits):
        cli.error("--extract and --fits must be used together")
    sums = json.loads(gzip.decompress(backoff.FILE.read_bytes()))
    if args.extract:
        raw = extract(args.extract, args.fits, args.protocol, args.workers, sums)
        blob = gzip.compress(json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    else:
        blob = FILE.read_bytes()
    result = summarize(args.protocol, json.loads(gzip.decompress(blob)), sums)
    if args.extract:
        save(FILE, blob)
    save(args.output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    print("maximum sum-model error", result["max_sum_error"])
    for label, statistics in result["mean"].items():
        print(label, statistics["simultaneous"])
