"""Choose a tree share on fitting requests by two distinct criteria.

python analysis/balance.py --protocol code/protocol --output out.json
python analysis/balance.py --extract ../.. --fits "$RUN/matched" --output out.json

CPU study, separate from the main model comparison. Offline replay needs NumPy,
balance_scores.json.gz, backoff_scores.json.gz and request manifests. Per-request
log mass ratios suffice to repeat the bisections. Stored interval endpoints
and their conditional KL differences certify all 180 one-dimensional optima.
Stored plan scores use the same
five fitted experts and held-out requests as backoff.py. Nothing is tuned against
the teacher test records, training labels or test request distribution.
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
import paired
import backoff
import trees
from channel import save

ROOT = Path(__file__).resolve().parents[1] / "code/protocol"
FILE = Path(__file__).with_name("balance_scores.json.gz")
LABELS, SEEDS = backoff.LABELS, backoff.SEEDS
ALPHA = np.asarray(backoff.ALPHAS)[:, None]
LOGIT = np.log(ALPHA) - np.log1p(-ALPHA)
KEYS = ("teacher_tv", "target_tv", "teacher_nll", "target_nll")
EXTRAS = ("posterior", "absolute_drift", "source_kl", "plan_kl")
BASE_COLS = [trees.METRICS.index(k) for k in ("teacher", "fidelity", *KEYS[2:])]
SEED, TOL = 20261212, 1e-10


def close(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0, equal_nan=False)
    return float(np.max(np.abs(a-b)))


def logistic(t):
    return np.exp(-np.logaddexp(0., -t))


def source_loss(z):
    """KL(Ber(alpha) || Ber(sigmoid(z))). Last two axes are alpha and seed."""
    return np.logaddexp(0., z) - np.logaddexp(0., LOGIT) - ALPHA*(z-LOGIT)


def calibrate(offsets):
    """All solves are independent across alpha and seed. One vote per request."""
    assert offsets.shape[1:] == (len(SEEDS),) and np.isfinite(offsets).all()
    u = offsets[:, None, :]
    left = LOGIT - offsets.max(0)
    right = LOGIT - offsets.min(0)
    for _ in range(64):
        mid = (left+right)/2
        below = logistic(mid+u).mean(0) < ALPHA
        left = np.where(below, mid, left)
        right = np.where(below, right, mid)
    opt = (left+right)/2
    p = logistic(opt+u)
    error = close(p.mean(0)-ALPHA, 0.)
    # Pythagorean identity for the Bernoulli objective. The optimal gradient
    # vanishes, so the reduction equals a mean KL between source posteriors.
    gain = (source_loss(LOGIT+u)-source_loss(opt+u)).mean(0)
    exact = (np.logaddexp(0., LOGIT+u) - np.logaddexp(0., opt+u) - p*(LOGIT-opt)).mean(0)
    close(gain, exact)
    assert gain.min() > -TOL
    return opt, error


def indices(codes, request):
    bits = sum(1 << j for j, _ in request)
    value = sum(v << j for j, v in request)
    return np.flatnonzero((codes & bits) == value)


def ratio(q, tree, idx):
    return np.log(tree[idx].sum()) - np.log(q[idx].sum(0))


def mixtures(q, tree, idx, priors):
    """Condition each joint on the request. V instead mixes two conditionals."""
    x, y = q[idx], tree[idx, None]
    qs, bs = x.sum(0), y.sum()
    q0, b0 = x/qs, y/bs
    desired = (1-ALPHA)*q0[:, None, :] + ALPHA*b0[:, None, :]
    out, costs = [], []
    for prior in priors:
        # Form the joint probabilities first, then normalize on this event.
        joint = (1-prior)*x[:, None, :] + prior*y[:, None, :]
        pred = joint / ((1-prior)*qs + prior*bs)
        costs.append((desired*np.log(desired/pred)).sum(0))
        out.append(pred)
    return out, np.stack(costs)


def score(q, tree, priors, idx, edge, test, target, grid):
    predictions, kl = mixtures(q, tree, idx, priors)
    # Test distributions use every accepted teacher and matching training row.
    teacher = np.bincount(test @ (1 << np.arange(grid.shape[1])), minlength=len(grid))[idx]
    pop = target[idx]
    assert teacher.sum() == len(test) and pop.sum() == edge["support"]
    refs = np.column_stack([teacher/teacher.sum(), pop/pop.sum()])
    p = np.column_stack([v.reshape(len(idx), -1) for v in predictions])
    close(p.sum(0), 1.)
    width = grid.shape[1] - len(edge["coarse"])
    triples = np.asarray(list(combinations(range(width), 3)))
    h = trees.projection(np.column_stack((p, refs)), triples)
    nll = -np.log(p).T @ refs
    values = np.column_stack([trees.distance(h[:-2], h[-2]),
                              trees.distance(h[:-2], h[-1]), nll])
    scores = values.reshape(len(priors), len(LABELS), len(SEEDS), len(KEYS)).mean(2)
    return scores, kl.mean(2)


# Target gap is 1e-6 nats per reply. Stop at half this tolerance to leave
# room for numerical errors in the independent full conditional KL check.
EPS = 1.e-6


def soft(z):
    return np.logaddexp(0., z)


def projected(terms, offset, v, mass, alpha_logit):
    """Minimize a full plan KL, up to an additive constant.

    The legal support and the two positive experts are fixed. With t=logit
    prior, the t-dependent part is mean_s softplus(t+offset_s) minus
    mean_x softplus(t+v_x) under the pooled desired law. Both second
    derivatives lie in [0,1/4]. Thus on [l,r] the function is bounded below
    by its smaller endpoint value minus (r-l)^2/32.

    'terms' contains the fixed fraction and calibrated logits as independent
    objective checks. Output one ordered list of scored endpoints covering
    the entire relevant interval. Computation is exact up to floating point.
    """
    lo, hi = alpha_logit-offset.max(), alpha_logit-offset.min()
    close(mass.sum(), 1.)
    mask = mass > 0
    mass, v = mass[mask], v[mask]

    def loss(ts):
        # Keep intermediate arrays bounded for 65,536 states.
        values = []
        for t in np.array_split(ts, 1+len(ts)//16):
            rows = soft(t[:, None]+offset).mean(1)
            values.append(rows - soft(t[:, None]+v) @ mass)
        return np.concatenate(values)
    reference = loss(np.asarray(terms))
    t = np.unique([lo, hi, *np.clip(terms, lo, hi)])
    values = loss(t)
    for _ in range(64):
        lower = np.minimum(values[:-1], values[1:])-np.diff(t)**2/32.
        improve = lower < values.min()-EPS/2
        if not improve.any():
            break
        extra = ((t[1:]+t[:-1])/2)[improve]
        values = np.r_[values, loss(extra)]
        t = np.r_[t, extra]
        order = np.argsort(t)
        t, values = t[order], values[order]
    else:
        raise ArithmeticError("Plan bound failed to close")
    return dict(logits=t.tolist(), relative_kl=(values-reference[0]).tolist(),
                calibrated_change=float(reference[1]-reference[0]))


def audit_certificate(offset, a, cert):
    """Check a complete interval partition and its deterministic gap."""
    ts = np.asarray(cert["logits"])
    v = np.asarray(cert["relative_kl"])
    assert ts.ndim == 1 and len(ts) and ts.shape == v.shape
    assert np.isfinite(ts).all() and np.isfinite(v).all() and np.all(np.diff(ts)>0.)
    close(ts[0], a-offset.max())
    close(ts[-1], a-offset.min())
    best = int(v.argmin())
    lower = np.minimum(v[:-1], v[1:])-np.diff(ts)**2/32.
    gap = max(0., float(v[best]-np.min(lower, initial=v[best])))
    assert gap <= EPS and v[best] <= min(0., cert["calibrated_change"])+EPS
    return ts[best], v[best], gap, len(ts)


def optimize(q, tree, codes, requests, offsets, calibrated):
    # Average the desired law across fitting requests using two accumulators.
    pooled_q, pooled_b = np.zeros_like(q), np.zeros_like(tree)
    for request in requests:
        idx = indices(codes, request)
        x, y = q[idx], tree[idx]
        pooled_q[idx] += x / x.sum(0)
        pooled_b[idx] += y / y.sum()
    pooled_q /= len(requests)
    pooled_b /= len(requests)
    v = np.log(tree[:, None]) - np.log(q)
    certs, plan = [], np.empty_like(calibrated)
    for i, a in enumerate(ALPHA[:, 0]):
        pooled = (1.-a)*pooled_q + a*pooled_b[:, None]
        row = []
        for k in SEEDS:
            off = offsets[:, k]
            prior = LOGIT[i, 0]
            cert = projected((prior, calibrated[i, k]), off, v[:, k], pooled[:, k], prior)
            plan[i, k] = audit_certificate(off, prior, cert)[0]
            row.append(cert)
        certs.append(row)
    return plan, certs


def evaluate(job):
    root, fits, protocol, domain, model, edges, val, ids = job
    folder = root/"repro"/("results_v2" if domain == "celeba" else "results_v2_"+domain)
    attrs = paired.read(protocol/domain/"attrs_selected.json")
    capacity = paired.read(protocol/domain/"capacity.json")["selected_C"]
    k = len(attrs)
    grid = trees.states(k)
    codes = np.arange(len(grid))
    path = f"llm_plans_{model}_"
    m = (50 if model == "qwen3-8b" else 150) if domain == "celeba" else 25
    pool = trees.checked_pool(folder/(path+"validation.npz"), val, m, k, True)
    records = np.concatenate(list(pool.values()))
    tree = trees.fit(records, grid)[0][:, 1]
    q = np.column_stack([backoff.saved_joint(fits/f"{domain}_{model}_seed{s}.npz",
                         grid, s, len(records), capacity) for s in SEEDS])
    requests = sorted(val)
    u = np.stack([ratio(q, tree, indices(codes, s)) for s in requests])
    opt, _ = calibrate(u)
    plan, certificates = optimize(q, tree, codes, requests, u, opt)
    priors = [ALPHA, logistic(opt), logistic(plan)]
    # Compute actual plan KL only as an audit of the bound, after calibration.
    costs = np.stack([mixtures(q, tree, indices(codes, s), priors)[1] for s in requests])
    for j, t in enumerate((LOGIT, opt, plan)):
        assert costs[:, j].min() >= -TOL
        assert np.max(costs[:, j]-source_loss(t+u[:, None, :])) <= TOL
    draws = 1000 if domain == "celeba" else 500
    test = trees.checked_pool(folder/(path+"test.npz"),
                              {trees.key(edges[i]["coarse"]) for i in ids}, draws, k, False)
    pop = paired.train(root, domain, attrs)
    target = np.bincount(pop @ (1 << np.arange(k)), minlength=len(grid))
    rows, gaps, offsets = [], [], []
    for i in ids:
        request = trees.key(edges[i]["coarse"])
        idx = indices(codes, request)
        offsets.append(ratio(q, tree, idx))
        values, kl = score(q, tree, priors, idx, edges[i], test[request], target, grid)
        rows.append(values)
        gaps.append(kl)
    result = dict(fit_offsets=u.tolist(), logits=opt.tolist(),
                  fit_plan_kl=costs.mean(0).tolist(), test_offsets=np.stack(offsets).tolist(),
                  test_plan_kl=np.stack(gaps).tolist(), scores=np.stack(rows)[:, 1].tolist(),
                  plan_scores=np.stack(rows)[:, 2].tolist(), certificates=certificates)
    print(domain, model, "mean calibrated priors", priors[1].mean(1), flush=True)
    return domain, model, result, np.stack(rows)[:, 0]


def original(data, d, m):
    group = data[d]["models"][m]
    return np.stack([np.asarray(group[a]) for a in LABELS], axis=1)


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
        for d, m, result, prev in pool.map(evaluate, jobs):
            result["max_original_error"] = close(prev, original(baseline, d, m)[:, :, BASE_COLS])
            out[d]["models"][m] = result
    return dict(alphas=LABELS, seeds=SEEDS, columns=KEYS, domains=out)


def diagnostics(z, plan):
    posterior = logistic(z)
    loss = source_loss(z)
    assert plan.min() >= -TOL and np.max(plan - loss.mean(2)) <= TOL
    return np.stack((posterior.mean(2), abs(posterior - ALPHA).mean(2),
                     loss.mean(2), plan), axis=2)


def summarize(protocol, data, baseline):
    assert tuple(data["alphas"]) == LABELS and tuple(data["seeds"]) == SEEDS
    assert tuple(data["columns"]) == KEYS
    rng = np.random.default_rng(SEED)
    metrics = KEYS + EXTRAS
    shape = (len(LABELS), 3, len(metrics))
    samples = np.zeros((paired.B,)+shape)
    point = np.zeros(shape)
    training, audits = [], []
    max_error, max_drift, settings = 0., 0., {}
    per_fit = []
    for d in paired.DOMAINS:
        _, val, keep, groups = paired.protocol(protocol/d)
        ids = np.flatnonzero(keep).tolist()
        block = data["domains"][d]
        assert ids == block["ids"] == baseline[d]["ids"]
        rows = []
        settings[d] = {}
        for m in paired.LLMS:
            obj = block["models"][m]
            u, v = np.array(obj["fit_offsets"]), np.array(obj["test_offsets"])
            assert u.shape == (len(val), len(SEEDS)) and v.shape == (len(ids), len(SEEDS))
            # Recover priors without looking at any scoring rows or labels.
            opt, error = calibrate(u)
            close(opt, np.asarray(obj["logits"]))
            max_drift = max(max_drift, error)
            max_error = max(max_error, obj["max_original_error"])
            train_kl = np.asarray(obj["fit_plan_kl"])
            test_kl = np.asarray(obj["test_plan_kl"])
            base = original(baseline, d, m)
            pair = [base[:, :, BASE_COLS], np.asarray(obj["scores"]), np.asarray(obj["plan_scores"])]
            assert train_kl.shape == (3, len(LABELS), len(SEEDS))
            assert test_kl.shape == (len(ids), 3, len(LABELS))
            assert len(obj['certificates']) == len(LABELS)
            plan = np.empty_like(opt)
            for i, row in enumerate(obj["certificates"]):
                assert len(row) == len(SEEDS)
                for k, cert in enumerate(row):
                    t, shift, gap, points = audit_certificate(u[:, k], LOGIT[i, 0], cert)
                    error = close(shift, train_kl[2, i, k]-train_kl[0, i, k])
                    close(cert["calibrated_change"], train_kl[1, i, k]-train_kl[0, i, k])
                    plan[i, k] = t
                    audits.append((gap, points, error))
                    per_fit.append(dict(domain=d, model=m, seed=k, alpha=LABELS[i],
                                        share_prior=float(logistic(opt[i, k])),
                                        plan_prior=float(logistic(t)),
                                        fixed_kl=float(train_kl[0, i, k]),
                                        share_kl=float(train_kl[1, i, k]),
                                        plan_kl=float(train_kl[2, i, k]),
                                        gap=gap, endpoints=points, direct_error=error))
            fitted, scored = [], []
            for j, z in enumerate((LOGIT, opt, plan)):
                p = logistic(z + u[:, None, :])
                kl = source_loss(z + u[:, None, :]).mean(0)
                assert train_kl[j].min() >= -TOL and np.max(train_kl[j]-kl) <= TOL
                prior = np.broadcast_to(logistic(z), opt.shape)
                fitted.append(np.stack((prior, p.mean(0), abs(p-ALPHA).mean(0),
                                        kl, train_kl[j]), axis=2))
                diag = diagnostics(z + v[:, None, :], test_kl[:, j])
                if j == 0:
                    close(diag[:, :, 0], base[:, :, len(trees.METRICS)])
                assert np.isfinite(pair[j]).all() and np.all(pair[j] >= -TOL)
                assert pair[j][:, :, :2].max() <= 1.+TOL
                scored.append(np.concatenate((pair[j], diag), axis=2))
            training.append(np.stack(fitted, axis=2))
            settings[d][m] = {label:dict(zip(metrics, change.tolist())) for label, change
                              in zip(LABELS, (scored[1]-scored[0]).mean(0))}
            settings[d][m]["plan_optimal"] = {label:dict(zip(metrics, change.tolist()))
                for label, change in zip(LABELS, (scored[2]-scored[0]).mean(0))}
            rows.append(np.stack(scored, axis=2))
        # Reuse one draw across all planners, weights, methods and outcomes
        # in a domain. Keep domains independent and equally weighted.
        x = np.mean(rows, axis=0)
        clusters, inv = np.unique(groups[keep], return_inverse=True)
        k = len(clusters)
        w = rng.multinomial(k, np.full(k, 1./k), size=paired.B)[:, inv]
        w = w/w.sum(1, keepdims=True)
        point += x.mean(0)/len(paired.DOMAINS)
        samples += (w @ x.reshape(len(x), -1)).reshape(samples.shape)/len(paired.DOMAINS)
    assert max_error < TOL
    train_rows = np.concatenate(training, axis=1)  # alpha x 60 fits x 3 arms x 5 statistics
    assert np.max(train_rows[:, :, 1, 3]-train_rows[:, :, 0, 3]) <= TOL
    assert len(audits) == len(LABELS)*len(SEEDS)*len(paired.DOMAINS)*len(paired.LLMS)
    assert np.max(train_rows[:, :, 2, 4]-np.min(train_rows[:, :, :2, 4], axis=2)) <= EPS
    train_avg = train_rows.mean(1)
    delta = point[:, 1] - point[:, 0]
    boot = samples[:, :, 1] - samples[:, :, 0]
    pdelta = point[:, 2] - point[:, 0]
    pboot = samples[:, :, 2] - samples[:, :, 0]
    # Keep the original 12-contrast bands for calibration. The joint family
    # covers both methods, all three shares and all four reference scores.
    scale = boot[:, :, :4].std(0, ddof=1)
    assert scale.min() > 0.
    maximum = np.max(np.abs((boot[:, :, :4]-delta[:, :4])/scale), axis=(1, 2))
    critical = float(np.quantile(maximum, .95, method="higher"))
    pscale = pboot[:, :, :4].std(0, ddof=1)
    assert pscale.min() > 0.
    pmax = np.max(np.abs((pboot[:, :, :4]-pdelta[:, :4])/pscale), axis=(1, 2))
    combined = float(np.quantile(np.maximum(maximum, pmax), .95, method="higher"))
    def intervals(values, draws):
        return {key: paired.ci(v, w) for key, v, w in zip(metrics, values, draws.T)}
    out = {}
    for i, label in enumerate(LABELS):
        fit = {arm:dict(zip(("prior", *EXTRAS), train_avg[i, j].tolist()))
               for j, arm in enumerate(("original", "balanced", "plan_optimal"))}
        fit["lower_plan_kl"] = int(np.sum(train_rows[i, :, 1, 4] < train_rows[i, :, 0, 4]))
        fit["smaller_prior"] = int(np.sum(train_rows[i, :, 1, 0] < train_rows[i, :, 0, 0]))
        fit["plan_smaller_prior"] = int(np.sum(train_rows[i, :, 2, 0] < train_rows[i, :, 0, 0]))
        fit["plan_lower_kl"] = int(np.sum(train_rows[i, :, 2, 4] < train_rows[i, :, 0, 4]))
        d = delta[i, :4]
        band = np.stack((d, d-critical*scale[i], d+critical*scale[i]), axis=1)
        common = {}
        for arm, center, sd in (("balanced", d, scale[i]), ("plan_optimal", pdelta[i, :4], pscale[i])):
            interval = np.stack((center, center-combined*sd, center+combined*sd), axis=1)
            common[arm] = dict(zip(KEYS, interval.tolist()))
        out[label] = dict(fitting=fit,
                          plan_optimal=intervals(point[i, 2], samples[:, i, 2]),
                          plan_delta=intervals(pdelta[i], pboot[:, i]),
                          simultaneous_all=common,
                          original=intervals(point[i, 0], samples[:, i, 0]),
                          balanced=intervals(point[i, 1], samples[:, i, 1]),
                          delta=intervals(delta[i], boot[:, i]),
                          simultaneous=dict(zip(KEYS, band.tolist())))
    verifies = np.asarray(audits)
    checks = dict(problems=len(audits), tolerance=EPS, max_gap=float(verifies[:, 0].max()),
                  max_endpoints=int(verifies[:, 1].max()), mean_endpoints=float(verifies[:, 1].mean()),
                  max_direct_kl_error=float(verifies[:, 2].max()))
    return dict(direction="balanced or plan-optimal minus original", certificates=checks,
                all_comparisons=2*scale.size, all_critical=combined, intervals="mean, lower, upper at 95 percent",
                seed=SEED, replicates=paired.B, comparisons=scale.size, critical=critical,
                max_original_error=max_error, max_fitting_share_error=max_drift,
                mean=out, setting_deltas=settings, per_fit=per_fit)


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
    baseline = json.loads(gzip.decompress(backoff.FILE.read_bytes()))
    if args.extract:
        raw = extract(args.extract, args.fits, args.protocol, args.workers, baseline)
        blob = gzip.compress(json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    else:
        blob = FILE.read_bytes()
    result = summarize(args.protocol, json.loads(gzip.decompress(blob)), baseline)
    if args.extract:
        save(FILE, blob)
    save(args.output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    print("certificates", result["certificates"])
    print("maximum original error", result["max_original_error"])
    print("maximum fitting share error", result["max_fitting_share_error"])
    for label, statistics in result["mean"].items():
        print(label, statistics["fitting"], statistics["simultaneous_all"])
