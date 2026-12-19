"""Refit four joints from aggregate planner counts and score disjoint parents.

    python analysis/counts.py --protocol code/protocol --output out.json
    python analysis/counts.py --domain sun --model llama3.1-8b --output sun.json

Only NumPy and SciPy are required. No benchmark labels, fitted parameters,
planner calls or record-level data are needed. --extract PROJECT_ROOT rebuilds
the complete planner_counts.json.gz from the original accepted planner pools.

The file is a JSON object indexed by domain, then planner. 'fit' is a single
histogram over all validation requests. 'test' maps decimal edge IDs to
held-out parent histograms. Each histogram is a sorted list of [code, count]
pairs with positive counts. Code = sum(x[j] * 2**j) in attrs_selected order.
The conditional likelihood uses the pooled state histogram and the number
of records per request. The latter is constant within each fitting pool.
"""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path

import grid
import numpy as np
from paired import DOMAINS, LLMS, protocol, read
import trees


FILE = Path(__file__).with_name('planner_counts.json.gz')
ARMS = ('independent', 'tree', 'pooled', 'conditional')
METRICS = ('teacher', 'teacher_nll', 'weight', 'separation', 'lci')


def unpack(pairs, k):
    """Return the dense count vector in the order of trees.states(k)."""
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs)
            or pairs.dtype.kind != 'i'):
        raise ValueError('Expected nonempty integer pairs')
    indices, values = pairs.T
    if (indices[0] < 0 or indices[-1] >= 1 << k or np.any(np.diff(indices) <= 0)
            or np.any(values <= 0)):
        raise ValueError('Invalid sparse histogram')
    counts = np.zeros(1 << k, dtype=np.int64)
    counts[indices] = values
    return counts


def pack(rows):
    codes = rows @ (1 << np.arange(rows.shape[1]))
    values = np.bincount(codes)
    ids = np.flatnonzero(values)
    return np.column_stack((ids, values[ids])).tolist()


def extract(root, folders):
    data = {}
    for d in DOMAINS:
        suffix = '' if d == 'celeba' else '_' + d
        pools = root / 'repro' / ('results_v2' + suffix)
        runs = root / 'repro' / ('runs_v2' + suffix)
        attrs = read(folders/d/'attrs_selected.json')
        edges, val, strict, _ = protocol(folders/d)
        if (read(runs/'attrs_selected.json') != attrs or read(pools/'edges_test.json') != edges
                or read(pools/'edges_validation.json') != read(folders/d/'edges_validation.json')):
            raise ValueError('Manifest mismatch')
        parents = {str(i): trees.key(edges[i]['coarse']) for i in np.flatnonzero(strict)}
        n = 1000 if d == 'celeba' else 500
        data[d] = {}
        for model in LLMS:
            prefix = f'llm_plans_{model}_'
            fit = trees.checked_pool(pools/(prefix+'validation.npz'), val,
                                     grid.budget(d, model), len(attrs), True)
            test = trees.checked_pool(pools/(prefix+'test.npz'), set(parents.values()),
                                      n, len(attrs), False)
            data[d][model] = {'fit': pack(np.concatenate(list(fit.values()))),
                              'test': {i: pack(test[q]) for i, q in parents.items()}}
    payload = json.dumps(data, separators=(',', ':')).encode()
    FILE.write_bytes(gzip.compress(payload, mtime=0))
    if gzip.decompress(FILE.read_bytes()) != payload:
        raise OSError('Could not verify planner count export')


def tree_laws(c, states):
    """Weighted marginals, smoothed by two records of uniform total mass."""
    k, n = states.shape[1], c.sum()
    # Compute all co-occurrences without expanding the count table.
    observed = c > 0
    x = states[observed].astype(float)
    cross = x.T @ (x * c[observed, None])
    marg = cross.diagonal()
    ones = (marg + 1) / (n + 2)
    single = np.column_stack([1 - ones, ones])
    product = np.log(single[np.arange(k), states]).sum(1)
    factors, candidates = {}, []
    for i, j in combinations(range(k), 2):
        both = cross[i, j]
        cells = [[n - marg[i] - marg[j] + both, marg[j] - both],
                 [marg[i] - both, both]]
        joint = (np.array(cells) + .5) / (n + 2)
        factor = np.log(joint / np.outer(single[i], single[j]))
        factors[i, j] = factor
        candidates.append((-(joint * factor).sum(), i, j))
    # Maximum mutual information spanning tree with lexicographic tie breaking.
    tree = product.copy()
    seen = {0}
    while len(seen) < k:
        _, i, j = min(item for item in candidates if (item[1] in seen) != (item[2] in seen))
        tree += factors[i, j][states[:, i], states[:, j]]
        seen.update([i, j])
    laws = np.exp(np.column_stack([product, tree]))
    np.testing.assert_allclose(states.T @ laws, np.column_stack([ones, ones]), atol=1e-12, rtol=0)
    return laws


def score(law, states, edge, teacher):
    """Exact conditional scores for each column of law. Teacher is a count vector."""
    fixed, values = zip(*trees.key(edge['coarse']))
    free = sorted(set(range(states.shape[1])).difference(fixed))
    subset = (states[:, fixed] == values).all(1)
    if np.any(teacher[~subset]):
        raise ValueError('Teacher state incompatible with parent')
    empirical = teacher[subset] / teacher.sum()
    # The remaining free bits preserve their relative little-endian order.
    parent = law[subset]
    parent /= parent.sum(0)
    bit = states[subset, edge['refinement_factor']].astype(bool)
    p = parent[bit].sum(0)
    pos = parent * bit[:, None]
    neg = parent * (~bit)[:, None]
    pos /= pos.sum(0)
    neg /= neg.sum(0)
    triple = np.array(list(combinations(range(len(free)), 3)))
    marginals = trees.projection(np.column_stack([parent, neg, pos, empirical]), triple)
    coarse, left, right = np.split(marginals[:-1], 3)
    teacher_tv = trees.distance(coarse, marginals[-1])
    teacher_nll = -empirical @ np.log(parent)
    t = edge['q_r1']
    error = np.abs(p - t)
    separation = trees.distance(left, right)
    lci = trees.distance(coarse, left + t * (right - left))
    np.testing.assert_allclose(lci, error * separation, atol=1e-12, rtol=0)
    return np.column_stack([teacher_tv, teacher_nll, error, separation, lci])


def refit(folders, domains, models):
    data = json.loads(gzip.decompress(FILE.read_bytes()))
    out = {}
    for d in domains:
        edges, val, strict, _ = protocol(folders/d)
        ids = np.flatnonzero(strict).tolist()
        k = len(read(folders/d/'attrs_selected.json'))
        states = trees.states(k)
        incidence = grid.incidence(states, sorted(val))
        n = 1000 if d == 'celeba' else 500
        for model in models:
            c = unpack(data[d][model]['fit'], k)
            sizes = np.full(len(val), grid.budget(d, model), dtype=float)
            if c.sum() != sizes.sum():
                raise ValueError('Wrong training budget')
            laws, diag = grid.fit(c, incidence, sizes)
            law = np.column_stack([tree_laws(c, states), laws['pooled'], laws['conditional']])
            if not np.all(law > 0):
                raise ArithmeticError('Expected full support')
            np.testing.assert_allclose(np.asfortranarray(law).sum(0), 1, atol=1e-12, rtol=0)
            test = data[d][model]['test']
            if set(test) != set(map(str, ids)):
                raise ValueError('Expected exactly the disjoint parents')
            rows = []
            for i in ids:
                counts = unpack(test[str(i)], k)
                if counts.sum() != n:
                    raise ValueError('Wrong test budget')
                rows.append(score(law, states, edges[i], counts))
            out[d, model] = (ids, np.stack(rows), diag)
            print(d, model, int(c.sum()), 'fitting records,', len(ids), 'parents', flush=True)
    return out


def verify(results):
    # Reference values enter only after the final fit and scoring pass.
    refs = [json.loads(gzip.decompress(path.read_bytes())) for path in (trees.SCORES, grid.FILE)]
    cols = [trees.METRICS.index(metric) for metric in METRICS]
    summary = {}
    comparisons, maximum = 0, 0.
    # Allow different BLAS implementations to stop at slightly different
    # points within the conditional grid solver's 1e-9 stationarity threshold.
    atol = 1e-7
    for (d, model), (ids, rows, diag) in results.items():
        block = {'parents': len(ids), 'grid_diagnostics': diag}
        for arm, values in zip(ARMS, rows.transpose(1, 0, 2)):
            ref = refs[int(arm in ('pooled', 'conditional'))][d]
            if ids != ref['ids'] or diag['n'] != ref['models'][model]['records']:
                raise ValueError('Mismatched comparison')
            target = np.array(ref['models'][model][arm])[:, cols]
            np.testing.assert_allclose(values, target, atol=atol, rtol=0, equal_nan=False,
                                       err_msg=f'{d} {model} {arm}')
            diff = np.abs(target - values).max(axis=0)
            block[arm] = {'mean': dict(zip(METRICS, values.mean(0).tolist())),
                          'max_abs_error': dict(zip(METRICS, diff.tolist()))}
            maximum = max(maximum, float(diff.max()))
            comparisons += values.size
        summary.setdefault(d, {})[model] = block
    return {'comparisons': comparisons, 'max_abs_error': maximum, 'tolerance': atol,
            'results': summary}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=grid.PROTOCOL)
    parser.add_argument('--extract', type=Path, help='rebuild all domains and models from project root')
    parser.add_argument('--domain', choices=DOMAINS)
    parser.add_argument('--model', choices=LLMS)
    parser.add_argument('--output', type=Path, default=Path('counts.json'))
    args = parser.parse_args()
    if args.extract:
        extract(args.extract, args.protocol)
    result = verify(refit(args.protocol, [args.domain] if args.domain else DOMAINS,
                          [args.model] if args.model else LLMS))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result['comparisons'], 'scalar scores checked, maximum absolute error', result['max_abs_error'])
