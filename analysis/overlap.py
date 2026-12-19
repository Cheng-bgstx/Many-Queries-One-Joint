"""Decompose the compatibility cost by the set of satisfied requests.

python analysis/overlap.py --protocol code/protocol --output overlap.json

CPU replay uses NumPy, SciPy, planner_counts.json.gz and the request manifests.
Teacher and control use the exact initial random streams and two folds of
origin.py. A second teacher split reuses the same records. Neither a previous
run nor model weights enter this diagnostic.

All entropies and log scores are in nats. Empirical costs use all replies.
Predictive scores use the opposite fold for fitting, with the entropy benchmark
computed on the scoring fold. Fold dependence is possible in the archived
sample pools. The two classifier scores do not estimate additive fractions.
"""
import argparse
import gzip
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import origin as o
from channel import save

TOL = 1e-9
# origin.py uses stream suffixes 1, 2, 3 for its subset diagnostics.
REPEAT = 4


def partition(mask):
    """Group observed states by their binary request-membership vectors."""
    sets, inverse, sizes = np.unique(mask.T, axis=0, return_inverse=True, return_counts=True)
    return sets, inverse.reshape(-1), sizes


def collapse(counts, ids, n_sets):
    return np.stack([np.bincount(ids, weights=row, minlength=n_sets) for row in counts])


def decomposition(h, mask, grouped, sets):
    """Check the capacity on plans and sets separately, including forced zeros."""
    hx, gx = o.maxentropy(h, mask)
    hb, gb = o.maxentropy(grouped, sets.T)
    np.testing.assert_allclose(hx, hb, atol=TOL, rtol=0)
    h_source = o.conditional_entropy(h)
    h_sets = o.conditional_entropy(grouped)
    within = h_sets - h_source
    between = hb - h_sets
    cost = hx - h_source
    if min(within, between) < -TOL or max(gx, gb) > TOL:
        raise ArithmeticError("Infeasible entropy decomposition")
    np.testing.assert_allclose(within + between, cost, atol=TOL, rtol=0)
    return dict(empirical_cost=float(cost), within_empirical=float(within),
                between_empirical=float(between), max_entropy_error=float(abs(hx-hb)),
                dual_gap=float(max(gx, gb)))


def examples():
    # Each row specifies one bit equal to 1. The columns are 110, 101, 011.
    x = np.asarray([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    h = np.asarray([[3, 1, 0], [1, 0, 3], [0, 3, 1]])
    mask = x.T.astype(bool)
    sets, ids, _ = partition(mask)
    cyc = decomposition(h, mask, collapse(h, ids, len(sets)), sets)
    expected = np.log(2.) + .75*np.log(.75) + .25*np.log(.25)
    np.testing.assert_allclose([cyc["within_empirical"], cyc["between_empirical"]],
                               [0., expected], atol=1e-12, rtol=0)
    odds = (h[0, 0]/h[1, 0]) * (h[1, 2]/h[2, 2]) * (h[2, 1]/h[0, 1])
    assert odds == 27.
    # The exchanged replies in Figure 2 share the same satisfied requests.
    mask = o.states(3)[:, :2].T == 0
    h = mask.astype(int)
    h[:, [0, 4]] = [[2, 0], [0, 2]]
    seen = h.sum(0) > 0
    h, mask = h[:, seen], mask[:, seen]
    sets, ids, _ = partition(mask)
    swap = decomposition(h, mask, collapse(h, ids, len(sets)), sets)
    np.testing.assert_allclose([swap["within_empirical"], swap["between_empirical"]],
                               [.5*np.log(2.), 0.], atol=1e-12, rtol=0)
    return dict(cycle=cyc, odds_product=float(odds), exchange=swap)


def prediction(train, test, mask, features, hmax):
    """Use the same signed linear classifier, penalty and optimizer as origin.py."""
    logg = o.classifier(train, mask, features)
    np.testing.assert_allclose((np.exp(logg)*mask).sum(0), 1., rtol=0, atol=TOL)
    score = hmax + (logg*test).sum()/test.sum()
    if score > hmax - o.conditional_entropy(test) + TOL:
        raise ArithmeticError("Classifier improved on the empirical source entropy")
    return float(score)


def folds(h, mask, sets, ids, rng, x=None):
    # Split *plans* before grouping. Splitting counts by set instead would
    # generally change the records assigned to the two folds.
    left, right = o.split(h, rng)
    aggregated = [collapse(side, ids, len(sets)) for side in (left, right)]
    scores, original = [], []
    error = 0.
    for j, (train, test) in enumerate(((left, right), (right, left))):
        fit, hold = aggregated[j], aggregated[1-j]
        hb, gap = o.maxentropy(hold, sets.T)
        assert gap <= TOL
        scores.append(prediction(fit, hold, sets.T, sets.astype(float), hb))
        if x is not None:
            hx, gap = o.maxentropy(test, mask)
            assert gap <= TOL
            np.testing.assert_allclose(hx, hb, atol=TOL, rtol=0)
            error = max(error, float(abs(hx-hb)))
            original.append(prediction(train, test, mask, x, hx))
    result = dict(set_scores=scores, score=float(np.mean(scores)))
    if original:
        result.update(original_scores=original, original_score=float(np.mean(original)),
                      max_fold_entropy_error=error)
    return result


def measure(hist, legal, x, cube_unique, rng, alternate=None):
    observed = hist.sum(0) > 0
    h, mask = hist[:, observed], legal[:, observed]
    assert not h[~mask].any() and np.all(h.sum(1) == h.sum(1)[0])
    sets, ids, sizes = partition(mask)
    grouped = collapse(h, ids, len(sets))
    assert not grouped[~sets.T].any()
    np.testing.assert_array_equal(grouped.sum(1), h.sum(1))
    # Reply-weighted uniqueness among observed states and on the whole cube.
    masses = h.sum(0) / h.sum()
    obs_unique = sizes[ids] == 1
    assert np.all(obs_unique[cube_unique[observed]])
    result = dict(n=int(h.sum()), requests=len(h), observed_plans=h.shape[1],
                  observed_sets=len(sets), distinct_ratio=float(len(sets)/h.shape[1]),
                  unique_observed_mass=float(masses[obs_unique].sum()),
                  unique_cube_mass=float(masses[cube_unique[observed]].sum()))
    result.update(decomposition(h, mask, grouped, sets))
    result.update(folds(h, mask, sets, ids, rng, x[observed]))
    if alternate is not None:
        result["repeat"] = folds(h, mask, sets, ids, alternate)
    return result


def summarize(rows):
    teacher, control = [[r[k] for r in rows] for k in ("teacher", "control")]
    def mean(blocks, k):
        return float(np.mean([b[k] for b in blocks]))
    repeat = [b["repeat"] for b in teacher]
    out = dict(settings=len(rows), observed_pairs=sum(t["requests"] for t in teacher),
               sets_teacher=mean(teacher, "score"), sets_control=mean(control, "score"),
               positive_teacher=sum(t["score"] > 0 for t in teacher),
               positive_control=sum(c["score"] > 0 for c in control),
               original_teacher=mean(teacher, "original_score"),
               original_control=mean(control, "original_score"),
               repeat_teacher=mean(repeat, "score"),
               positive_repeat=sum(t["score"] > 0 for t in repeat),
               max_split_change=max(abs(t["score"]-r["score"]) for t, r in zip(teacher, repeat)),
               max_entropy_error=max(max(t["max_fold_entropy_error"], t["max_entropy_error"])
                                     for t in teacher+control))
    for metric in ("within_empirical", "between_empirical", "empirical_cost", "distinct_ratio",
                   "unique_observed_mass", "unique_cube_mass"):
        out[metric] = mean(teacher, metric)
        out[metric+"_control"] = mean(control, metric)
    return out


def run(protocol):
    tests = examples()
    data = json.loads(gzip.decompress(o.counts.FILE.read_bytes()))
    rows = []
    for d, domain in enumerate(o.DOMAINS):
        folder = protocol/domain
        edges, _, keep, _ = o.protocol(folder)
        parents = np.flatnonzero(keep)
        k = len(o.read(folder/"attrs_selected.json"))
        x = o.states(k)
        legal = np.ones((len(parents), len(x)), bool)
        for j, i in enumerate(parents):
            for a, value in edges[i]["coarse"].items():
                legal[j] &= x[:, int(a)] == value
        _, inverse, sizes = partition(legal)
        cube_unique = sizes[inverse] == 1
        for m, model in enumerate(o.LLMS):
            rec = data[domain][model]
            assert set(rec["test"]) == set(map(str, parents))
            h = np.stack([o.counts.unpack(rec["test"][str(i)], k) for i in parents])
            draws = 1000 if domain == "celeba" else 500
            assert np.all(h.sum(1) == draws)
            rng = np.random.default_rng([o.SEED, d, m])
            extra = np.random.default_rng([o.SEED, d, m, REPEAT])
            teacher = measure(h, legal, x, cube_unique, rng, extra)
            # Advance the original stream only for the matched control and
            # its split. The repeat stream cannot change this control.
            law = o.counts.unpack(rec["fit"], k) + 1./len(x)
            q = legal*law
            q /= q.sum(1, keepdims=True)
            null = np.stack([rng.multinomial(draws, p) for p in q])
            control = measure(null, legal, x, cube_unique, rng)
            rows.append(dict(domain=domain, model=model, teacher=teacher, control=control,
                             empirical_cost=teacher["empirical_cost"],
                             between_empirical=teacher["between_empirical"]))
            print(domain, model, teacher["score"], control["score"], flush=True)
    return dict(summary=summarize(rows), settings=rows, examples=tests,
                initial_seed=o.SEED, repeat_stream=REPEAT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=o.ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.protocol)
    save(args.output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    print(json.dumps(result["summary"], indent=2))
