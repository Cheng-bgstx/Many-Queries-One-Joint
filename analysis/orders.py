"""Compare two sequential attribute orders against a single teacher reply.

python analysis/orders.py --protocol code/protocol --output out.json
python analysis/orders.py --protocol code/protocol --extract ROOT --output out.json

Default replay requires NumPy, paired.py, channel.py, orders_scores.json.gz
and planner_counts.json.gz. It reconstructs all five-request groups from the
manifests, then simulates compatible controls from the pooled fitting counts.
Extraction additionally reads accepted teacher pools under ROOT/repro. Each
stored histogram contains counts of four indicators for one cell, including
their co-occurrences at equal row indices. No new teacher calls are made.

This measures the parsed, overwritten teacher pipeline on a combined workload
that includes fitting requests. A second step is a fresh request with one extra
specified bit. No message history or alternative word order is evaluated.
"""
import argparse
import gzip
from itertools import combinations, permutations
import json
from pathlib import Path
import time

import paired
from channel import save
import numpy as np

HERE = Path(__file__).resolve().parent
FILE = HERE/"orders_scores.json.gz"
POOLED = HERE/"planner_counts.json.gz"
N, REPS, SEED = 24, 1000, 20261212
DOMAINS, MODELS = paired.DOMAINS, paired.LLMS
METRICS = ("orders", "first_vs_once", "reverse_vs_once", "average_vs_once")
CELL_A, CELL_B = np.arange(4)//2, np.arange(4)%2
# A row with indicator pattern r contributes to all intersections contained in r.
BITS = np.arange(16)
SUBSETS = ((BITS[:, None] & BITS) == BITS).astype(float)


def write(path, data):
    for attempt in range(31):
        try:
            save(path, data)
            return
        except OSError as e:
            if attempt == 30 or e.errno not in (28, 122):
                raise
            time.sleep(10)


def key(d):
    return tuple(sorted((int(i), int(v)) for i, v in d.items()))


def design(protocol):
    train, test = (set().union(*(paired.requests(e) for e in paired.read(
        protocol/f"edges_{s}.json"))) for s in ("validation", "test"))
    full = train | test
    k = len(paired.read(protocol/"attrs_selected.json"))
    groups, attrs = [], []
    for q in sorted(full):
        axes = {}
        for j in range(k):
            if j in dict(q):
                continue
            children = [tuple(sorted((*q, (j, v)))) for v in range(2)]
            if all(a in full for a in children):
                axes[j] = children
        for i, j in combinations(axes, 2):
            groups.append([q, *axes[i], *axes[j]])
            attrs.append((i, j))
    active = sorted(set().union(*(set(g) for g in groups)))
    ids = {q: i for i, q in enumerate(active)}
    rows = np.array([[ids[q] for q in g] for g in groups])
    components = np.arange(len(groups))
    for i, g in enumerate(groups):
        for j, h in enumerate(groups[:i]):
            if set(g).intersection(h):
                components[components == components[i]] = components[j]
    _, components = np.unique(components, return_inverse=True)
    return dict(k=k, train=train, test=test, prompts=active, rows=rows, attrs=np.array(attrs),
                components=components, validation=np.array([set(g) <= train for g in groups]),
                test_only=np.array([set(g) <= test for g in groups]))


def indices(info):
    q, i0, i1, j0, j1 = info["rows"].T
    i, j = info["attrs"].T
    by_i = np.stack([i0, i1], axis=1)[:, CELL_A]
    by_j = np.stack([j0, j1], axis=1)[:, CELL_B]
    return q[:, None], by_i, by_j, i[:, None], j[:, None]


def indicators(states, lookup):
    """Input is [repeat, unique request, position] packed binary plans.

    Return four Boolean factors X,Y,Z,W for each (a,b). The forward
    probability is EX EY, the reverse is EZ EW and one-shot is E[XZ].
    """
    parent, by_i, by_j, i, j = lookup

    def event(prompts, cols, values):
        x = states[:, prompts, :]
        return ((x >> cols[..., None]) & 1) == values[:, None]

    x = event(parent, i, CELL_A)
    y = event(by_i, j, CELL_B)
    z = event(parent, j, CELL_B)
    w = event(by_j, i, CELL_A)
    return x + 2*y + 4*z + 8*w


def histogram(codes):
    shape = codes.shape[:-1]
    ids = codes.reshape(-1, codes.shape[-1]) + 16*np.arange(np.prod(shape))[:, None]
    return np.bincount(ids.ravel(), minlength=np.prod(shape)*16).reshape(*shape, 16)


def u4(h, a, b, c, d):
    """Unnormalized sum on ordered tuples of four mutually distinct positions.

    Inclusion-exclusion on partitions of four positions. A block of size l
    contributes (-1)^(l-1) (l-1)! times its indicator intersection count.
    """
    A, B, C, D = (h[..., j] for j in (a, b, c, d))
    ab, ac, ad, bc, bd, cd = (h[..., u | v] for u, v in combinations((a, b, c, d), 2))
    pairs = (ab*C*D + ac*B*D + ad*B*C + bc*A*D + bd*A*C + cd*A*B)
    doubles = ab*cd + ac*bd + ad*bc
    triples = (h[..., a|b|c]*D + h[..., a|b|d]*C +
               h[..., a|c|d]*B + h[..., b|c|d]*A)
    return A*B*C*D - pairs + doubles + 2*triples - 6*h[..., a|b|c|d]


def summarize_cells(cells):
    a, b, c = [x.sum(axis=-1) for x in cells]
    return np.stack((a, b, c, (b+c)/2), axis=-1)


def estimate(hist):
    h = hist @ SUBSETS
    n = h[..., 0]
    assert np.all(n >= 4)
    norm = n*(n-1)*(n-2)*(n-3)
    # XZ is the simultaneous event at the parent. Multiply it by constant 1.
    laws = [(1, 2), (4, 8), (5, 0)]
    diag = [u4(h, *p, *p) for p in laws]
    return summarize_cells([(diag[i]+diag[j]-2*u4(h, *laws[i], *laws[j]))/norm
                            for i, j in combinations(range(3), 2)])


def halves(split):
    """Use disjoint row indices within each half, then multiply across halves."""
    h = split @ SUBSETS
    n = h[..., 0]
    p = [(h[..., u]*h[..., v]-h[..., u|v])/(n*(n-1))
         for u, v in [(1, 2), (4, 8), (5, 0)]]
    return summarize_cells([np.prod(x-y, axis=-2) for x, y in combinations(p, 2)])


def plugin(hist):
    h = hist @ SUBSETS
    p = [h[..., u]*h[..., v]/h[..., 0]**2 for u, v in [(1, 2), (4, 8), (5, 0)]]
    return summarize_cells([(x-y)**2 for x, y in combinations(p, 2)])


def self_test():
    # Check inclusion-exclusion on random indicator patterns by enumerating
    # all 1,680 ordered tuples on each randomly chosen eight-position sample.
    rng = np.random.default_rng(SEED+1)
    codes = rng.integers(0, 16, size=(20, 4, N))
    a, b, c, d = np.array(list(permutations(range(8), 4))).T
    tests = []
    for _ in range(6):
        sample = codes[..., rng.choice(N, 8, replace=False)]
        h = SUBSETS[sample]

        def products(i, j):
            laws = [h[..., i, u]*h[..., j, v] for u, v in [(1, 2), (4, 8), (5, 0)]]
            return np.stack([p-q for p, q in combinations(laws, 2)], axis=-1)

        brute = (products(a, b)*products(c, d)).mean(-2).sum(-2)
        expected = estimate(histogram(sample))[..., :3]
        np.testing.assert_allclose(brute, expected, rtol=0, atol=1.e-14)
        tests.append(float(np.max(np.abs(brute-expected))))
    return max(tests)


def audit_group(states, info, group, hist):
    """Independent check using all 24P4=255,024 assignments on one actual group."""
    p, i0, i1, j0, j1 = info["rows"][group]
    i, j = info["attrs"][group]
    a, b, c, d = np.array(list(permutations(range(N), 4))).T
    cells = []
    tables = [[], [], []]
    for u, v in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x = ((states[p] >> i) & 1) == u
        y = ((states[[i0, i1][u]] >> j) & 1) == v
        z = ((states[p] >> j) & 1) == v
        w = ((states[[j0, j1][v]] >> i) & 1) == u
        tables[0].append(x.mean()*y.mean())
        tables[1].append(z.mean()*w.mean())
        tables[2].append((x & z).mean())

        def differences(first, second):
            forward = (x[first] & y[second]).astype(int)
            reverse = (z[first] & w[second]).astype(int)
            once = x[first] & z[first]
            return np.array([forward-reverse, forward-once, reverse-once])

        cells.append((differences(a, b)*differences(c, d)).mean(axis=1))
    np.testing.assert_allclose(np.sum(tables, axis=1), 1., atol=1.e-14, rtol=0)
    naive = [np.sum((np.array(r)-s)**2) for r, s in combinations(tables, 2)]
    np.testing.assert_allclose(naive, plugin(hist)[group, :3], atol=1.e-14, rtol=0)
    brute = np.sum(cells, axis=0)
    fast = estimate(hist)[group, :3]
    np.testing.assert_allclose(brute, fast, atol=1.e-14, rtol=0)
    return dict(group=int(group), tuples=len(a), max_error=float(np.max(np.abs(fast-brute))))


def extract(root, protocol):
    result = {}
    rng = np.random.default_rng(SEED+2)
    for domain in DOMAINS:
        p = protocol/domain
        info = design(p)
        rs = root/"repro"/("results_v2"+("" if domain == "celeba" else "_"+domain))
        for part in ("test", "validation"):
            assert paired.read(rs/f"edges_{part}.json") == paired.read(p/f"edges_{part}.json")
        tab = dict(prompts=info["prompts"], rows=info["rows"].tolist(),
                   attrs=info["attrs"].tolist(), teachers={}, checks={})
        for model in MODELS:
            states = []
            stem = rs/f"llm_plans_{model}"
            with np.load(str(stem)+"_validation.npz") as val, np.load(str(stem)+"_test.npz") as test:
                names = {key(json.loads(s)): (test, s) for s in test.files}
                # Use validation whenever available. Do not count duplicate prompts twice.
                names.update({key(json.loads(s)): (val, s) for s in val.files})
                for q in info["prompts"]:
                    archive, s = names[q]
                    assert (archive is val) == (q in info["train"])
                    x = archive[s][:N]
                    assert x.shape == (N, info["k"]) and np.isin(x, (0, 1)).all()
                    assert all(np.all(x[:, i] == v) for i, v in q)
                    states.append(x @ (1 << np.arange(info["k"])))
            code = indicators(np.array(states)[None], indices(info))[0]
            split = histogram(code.reshape(*code.shape[:-1], 2, N//2)).swapaxes(1, 2)
            assert split.shape == (len(info["rows"]), 2, 4, 16)
            tab["teachers"][model] = split.tolist()
            group = rng.integers(len(info["rows"]))
            tab["checks"][model] = audit_group(np.array(states), info, group, split.sum(axis=1))
        result[domain] = tab
    write(FILE, gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))


def compatible(info, fit, seed):
    """One positive joint per setting. All workload overlaps are preserved.

    Add one uniform pseudo-observation to the pooled fitting histogram.
    Draw the same number of records per unique request as for the teacher.
    Rows, requests, teachers and repetitions are independent in this control.
    """
    k = info["k"]
    codes = np.arange(1 << k)
    mass = np.full(len(codes), 1./len(codes))
    keys, values = np.array(fit).T
    assert np.all(np.diff(keys)>0) and np.all(values>0)
    mass[keys] += values
    rng = np.random.default_rng(seed)
    states = np.empty((REPS, len(info["prompts"]), N), dtype=np.uint16)
    for j, q in enumerate(info["prompts"]):
        mask = sum(1 << i for i, _ in q)
        target = sum(v << i for i, v in q)
        valid = codes[(codes & mask) == target]
        cumulative = np.cumsum(mass[valid])
        states[:, j] = valid[np.searchsorted(cumulative, rng.random((REPS, N))*cumulative[-1])]
    rows = []
    for chunk in np.array_split(states, 20):
        hist = histogram(indicators(chunk, indices(info)))
        rows.append(np.stack([estimate(hist).mean(1), plugin(hist).mean(1)], axis=-2))
    return np.concatenate(rows)


def metrics(v):
    return dict(zip(METRICS, np.asarray(v).tolist()))


def control_report(x):
    stats = {}
    for j, name in enumerate(("distinct", "plugin")):
        z = x[:, j]
        lo, hi = np.quantile(z, [.025, .975], axis=0)
        stats[name] = dict(mean=metrics(z.mean(0)), sd=metrics(z.std(0, ddof=1)),
                           q025=metrics(lo), q975=metrics(hi))
    return stats


def replay(protocol):
    data = json.loads(gzip.decompress(FILE.read_bytes()))
    pools = json.loads(gzip.decompress(POOLED.read_bytes()))
    results = dict(seed=SEED, simulations=REPS, responses_per_prompt=N,
                   brute_force_max_error=self_test(), domains={},
                   weighting="Equal groups in each domain, then equal teachers and domains",
                   convention="First attribute has lower index. Average vs once is the mean of two squared distances.")
    overall, by_model = [], {model: [] for model in MODELS}
    total_groups = total_parents = total_test = 0
    for di, domain in enumerate(DOMAINS):
        tab = data[domain]
        info = design(protocol/domain)
        assert json.loads(json.dumps(info["prompts"])) == tab["prompts"]
        np.testing.assert_array_equal(info["attrs"], tab["attrs"])
        np.testing.assert_array_equal(info["rows"], tab["rows"])
        components = info["components"]
        n_groups = len(components)
        sizes = np.bincount(components)
        _, parents, num = np.unique(info["rows"][:, 0], return_inverse=True, return_counts=True)
        large = int(sizes.argmax())
        rec = results["domains"][domain] = dict(
            groups=n_groups, parents=len(num), prompts=len(info["prompts"]),
            validation=int(info["validation"].sum()), test=int(info["test_only"].sum()),
            components=len(sizes), largest=int(sizes.max()), teachers={})
        total_groups += n_groups
        total_parents += len(num)
        total_test += rec["test"]
        for mi, model in enumerate(MODELS):
            split = np.array(tab["teachers"][model])
            assert split.shape == (n_groups, 2, 4, 16) and split.min() >= 0
            assert np.all(split.sum(-1) == N//2)
            h = split.sum(axis=1)
            u = estimate(h)
            assert u.shape == (n_groups, 4)
            values = dict(distinct=u.mean(0), halves=halves(split).mean(0),
                          plugin=plugin(h).mean(0), validation=u[info["validation"]].mean(0),
                          without_largest=u[components != large].mean(0),
                          equal_parents=np.average(u, axis=0, weights=1./num[parents]))
            simulation = compatible(info, pools[domain][model]["fit"], [SEED, di, mi])
            obs = {key: metrics(val) for key, val in values.items()}
            check = tab["checks"][model]
            assert check["tuples"] == 255024 and check["max_error"] < 1.e-14
            rec["teachers"][model] = dict(observed=obs, compatible=control_report(simulation),
                                          extraction_check=check)
            values["compatible"] = simulation
            overall.append(values)
            by_model[model].append(values)
            print(domain, model, float(values["distinct"][0]), flush=True)
    assert (total_groups, total_parents, total_test) == (249, 107, 1)
    results.update(groups=total_groups, parents=total_parents, test_groups=total_test)

    def combine(rows):
        averaged = {k: np.mean([a[k] for a in rows], axis=0) for k in rows[0]}
        ctrl = control_report(averaged.pop("compatible"))
        return dict(observed={k: metrics(v) for k, v in averaged.items()}, compatible=ctrl)

    results["teachers"] = {m: combine(rows) for m, rows in by_model.items()}
    results["overall"] = combine(overall)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=HERE.parent/"code/protocol")
    p.add_argument("--extract", type=Path, help="Original experiment root")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.extract:
        extract(args.extract, args.protocol)
    result = replay(args.protocol)
    write(args.output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
