"""Explain the conditional-minus-pooled NLL change of 60 matched mixture fits.

python analysis/decompose.py --protocol code/protocol --output out.json
python analysis/decompose.py --extract ROOT --fits "$RUN/matched" --output out.json

Replay needs NumPy, SciPy, the protocol and three released gzip files. It solves
the maximum-entropy problem anew on each planner's held-out parent counts.
Extraction also reads ROOT/data and the five pairs of fits per setting. It
enumerates each fitted law, exports only aggregate log scores and reference
entropies, and checks every request NLL against refit_scores.json.gz.

Each setting has its own fixed uniform distribution over disjoint parents.
All replies enter the empirical teacher law. This differs from origin.py's W,
which uses sample splitting and a learned source predictor. The test-set
infimum is a descriptive, optimistic benchmark. Sparse counts can inflate
the empirical compatibility cost even for a compatible teacher. In paired
differences the entropy terms cancel. Both component changes are averages of
log-score differences, unbiased for this workload if the scoring frequencies
have the right conditional mean given the fits. No independence claim about
archived samples or inference across workloads is made here.
"""
import argparse
import gzip
import json
from pathlib import Path

from paired import DOMAINS, LLMS, protocol, read, train
import numpy as np
from scipy.special import logsumexp, xlogy

import counts
import origin
from channel import save
from trees import states, key

FILE = Path(__file__).with_name("decomposition_scores.json.gz")
CHECK = Path(__file__).with_name("refit_scores.json.gz")
SEEDS = tuple(range(5))
ARMS = ("pooled", "conditional")
REFERENCES = ("teacher", "target")
TERMS = ("plan_kl", "source_kl", "nll")
TOL = 1e-9


def close(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0, equal_nan=False)
    return float(np.max(np.abs(np.subtract(a, b))))


def entropies(rows, legal):
    """Rows are P(X|R=s). Each request receives mass 1/n."""
    close(rows.sum(1), 1.)
    assert np.all(rows >= 0) and not rows[~legal].any()
    mu = rows.mean(0)
    hmax, gap = origin.maxentropy(rows, legal)
    return dict(plan=float(-xlogy(mu, mu).sum()),
                reply=float(-xlogy(rows, rows).sum()/len(rows)),
                source=float(origin.conditional_entropy(rows)),
                max_source=float(hmax), dual_gap=float(gap))


def baseline(h, n, reference):
    # H_Gamma(X|R) = H_P(X|R) + C = H_P(X) + H_Gamma(R|X) - H(R).
    assert min(h.values()) >= -TOL and h["dual_gap"] <= TOL
    assert h["max_source"] <= np.log(n)+TOL
    close(h["plan"] + h["source"], h["reply"] + np.log(n))
    cost = h["max_source"] - h["source"]
    if reference == "target":
        # Exact conditionals of a single empirical training distribution.
        close(cost, 0.)
        cost = 0.
    assert cost >= -TOL
    optimum = h["reply"] + cost
    close(optimum, h["plan"] + h["max_source"] - np.log(n))
    return dict(reply_entropy=h["reply"], empirical_cost=cost,
                empirical_infimum=optimum)


def evaluate(law, legal, rows):
    """Enumerate Q_q(s,x) = q(x) 1{x satisfies s} / (n q(E_s))."""
    close(law.sum(), 1.)
    assert np.all(law > 0)
    n = len(legal)
    mass = legal @ law
    covered = legal.any(0)
    joint = legal[:, covered] * law[covered] / (n*mass[:, None])
    marginal = joint.sum(0)
    close(marginal.sum(), 1.)
    posterior = joint / marginal
    close(posterior.sum(0), 1.)
    # Log posterior is additive on allowed cells. Its cross-entropy is the
    # same under P and Gamma. The model keeps all legal cells, including
    # cells forced to zero in the empirical maximum-entropy coupling.
    out = dict(log_request=np.log(mass).tolist())
    for name, p in rows.items():
        u = p[:, covered] / n
        out[name] = dict(state_loss=(-p @ np.log(law)).tolist(),
                         plan_ce=float(-u.sum(0) @ np.log(marginal)),
                         source_ce=float(-xlogy(u, posterior).sum()))
    return out


def extract_fits(fits, domain, model, capacity, x, legal, rows):
    result = {a: [] for a in ARMS}
    for seed in SEEDS:
        with np.load(fits/f"{domain}_{model}_seed{seed}.npz") as z:
            assert z["seed"] == seed and z["steps"] == 4000
            assert z["batch"] == 16384 and z["lr"] == .05
            for arm in ARMS:
                lp, b = z[arm+"_log_pi"], z[arm+"_logits"]
                assert b.shape == (capacity, x.shape[1]) and lp.shape == (capacity,)
                offset = lp - np.logaddexp(0., b).sum(1)
                logq = np.concatenate([logsumexp(block @ b.T + offset, axis=1)
                                       for block in np.array_split(x, len(x)//1024)])
                result[arm].append(evaluate(np.exp(logq), legal, rows))
    return result


def compare(record, saved, h, n, name, checks):
    base = baseline(h, n, name)
    checks["max_entropy_dual_gap"] = max(checks["max_entropy_dual_gap"], h["dual_gap"])
    scores = {}
    for arm in ARMS:
        assert len(record[arm]) == len(SEEDS)
        # refit_stats stores teacher and target NLL in the final two columns.
        reference = np.asarray(saved[arm])[:, :, 5 + REFERENCES.index(name)]
        assert reference.shape == (len(SEEDS), n)
        values = []
        for seed in SEEDS:
            z = record[arm][seed]
            s = z[name]
            log_mass = np.asarray(z["log_request"])
            nll = np.asarray(s["state_loss"]) + log_mass
            assert nll.shape == log_mass.shape == (n,) and np.all(log_mass <= TOL)
            err = close(nll, reference[seed])
            checks["request_nll_count"] += n
            checks["max_request_nll_error"] = max(checks["max_request_nll_error"], err)
            plan = s["plan_ce"] - h["plan"]
            source = s["source_ce"] - h["max_source"]
            assert min(plan, source) >= -TOL
            err = close(base["empirical_infimum"] + plan + source, nll.mean())
            checks["max_decomposition_error"] = max(checks["max_decomposition_error"], err)
            values.append([plan, source, nll.mean()])
        scores[arm] = np.asarray(values)
    delta = scores["conditional"] - scores["pooled"]
    for j, component in enumerate(("plan_ce", "source_ce")):
        # These paired changes can be obtained without estimating any entropy.
        close(delta[:, j], [a[name][component] - b[name][component] for a, b in
                            zip(record["conditional"], record["pooled"])])
    err = close(delta[:, 0] + delta[:, 1], delta[:, 2])
    checks["max_delta_error"] = max(checks["max_delta_error"], err)
    scores["delta"] = delta
    return base, scores


def summary(base, scores, per_seed=False):
    out = dict(base)
    for arm, a in scores.items():
        out[arm] = dict(zip(TERMS, a.mean(0).tolist()))
        if per_seed:
            out[arm + "_by_seed"] = dict(zip(TERMS, a.T.tolist()))
    for sign, condition in (("negative", scores["delta"] < 0),
                            ("positive", scores["delta"] > 0)):
        out[sign + "_changes"] = dict(zip(TERMS, condition.sum(0).tolist()))
        out[sign + "_both_components"] = int(condition[:, :2].all(1).sum())
    return out


def run(folders, root=None, fits=None):
    data = json.loads(gzip.decompress(counts.FILE.read_bytes()))
    refits = json.loads(gzip.decompress(CHECK.read_bytes()))
    packaged = {} if root else json.loads(gzip.decompress(FILE.read_bytes()))
    checks = dict(request_nll_count=0, max_request_nll_error=0., max_decomposition_error=0.,
                  max_entropy_dual_gap=0., max_delta_error=0.)
    settings, all_scores = {}, {name: [] for name in REFERENCES}
    for domain in DOMAINS:
        folder = folders/domain
        edges, _, keep, _ = protocol(folder)
        ids = np.flatnonzero(keep).tolist()
        assert refits[domain]["ids"] == ids
        attrs = read(folder/"attrs_selected.json")
        k, n = len(attrs), len(ids)
        x = states(k)
        parents = [key(edges[i]["coarse"]) for i in ids]
        assert len(set(parents)) == n
        legal = np.ones((n, len(x)), bool)
        for j, request in enumerate(parents):
            for a, t in request:
                legal[j] &= x[:, a] == t
        if root:
            capacity = read(folder/"capacity.json")["selected_C"]
            records = train(root, domain, attrs)
            c = np.bincount(records @ (1 << np.arange(k)), minlength=len(x))
            target = legal * c
            np.testing.assert_array_equal(target.sum(1), [edges[i]["support"] for i in ids])
            target = target / target.sum(1, keepdims=True)
            packaged[domain] = dict(ids=ids, target_entropy=entropies(target, legal), models={})
        group = packaged[domain]
        assert group["ids"] == ids
        settings[domain] = {}
        for model in LLMS:
            raw = data[domain][model]["test"]
            assert set(raw) == set(map(str, ids))
            hist = np.stack([counts.unpack(raw[str(i)], k) for i in ids])
            assert np.all(hist.sum(1) == (1000 if domain == "celeba" else 500))
            teacher = hist / hist.sum(1, keepdims=True)
            h = dict(teacher=entropies(teacher, legal), target=group["target_entropy"])
            if root:
                group["models"][model] = extract_fits(fits, domain, model, capacity, x,
                                                      legal, dict(teacher=teacher, target=target))
            setting = settings[domain][model] = {}
            for name in REFERENCES:
                base, scores = compare(group["models"][model], refits[domain]["models"][model],
                                       h[name], n, name, checks)
                all_scores[name].append((base, scores))
                setting[name] = summary(base, scores, per_seed=True)
    overall = {}
    for name, blocks in all_scores.items():
        # There are five seeds per setting, so their concatenation gives
        # equal weight to each setting independently of the number of parents.
        base = {key: float(np.mean([b[key] for b, _ in blocks])) for key in blocks[0][0]}
        scores = {arm: np.vstack([s[arm] for _, s in blocks]) for arm in (*ARMS, "delta")}
        overall[name] = summary(base, scores)
    if root:
        binary = json.dumps(packaged, allow_nan=False, separators=(",", ":")).encode()
        save(FILE, gzip.compress(binary, mtime=0))
    return dict(delta="conditional minus pooled", units="nats per reply", seeds=SEEDS,
                mean=overall, checks=checks, settings=settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=origin.ROOT)
    parser.add_argument("--extract", type=Path, metavar="ROOT")
    parser.add_argument("--fits", type=Path, help="Directory containing the 60 matched NPZ files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.extract) != bool(args.fits):
        parser.error("--extract and --fits must be used together")
    out = run(args.protocol, args.extract, args.fits)
    save(args.output, (json.dumps(out, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps({k: out[k] for k in ("mean", "checks")}, indent=2))
