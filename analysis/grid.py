"""Full-state conditional maximum likelihood with one uniform pseudo-record.

python grid.py --protocol ../code/protocol --output grid.json
python grid.py --extract PROJECT_ROOT --protocol ../code/protocol --output grid.json

Replay needs NumPy. Extraction also needs SciPy and the saved planner replies
and population attributes. Extraction updates grid_scores.json.gz in place.
"""
import argparse
import gzip
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from paired import DOMAINS, LLMS, protocol, read
from theory_checks import key

FILE = Path(__file__).with_name('grid_scores.json.gz')
PROTOCOL = Path(__file__).resolve().parents[1] / 'code/protocol'
TOL = 1e-9


def incidence(states, reqs):
    """A[s,x] indicates whether x agrees with request s, in the scorer's order."""
    from scipy.sparse import csr_matrix
    k = states.shape[1]
    if len(states) != 2**k or not np.isin(states, (0, 1)).all():
        raise ValueError('The state table must contain all binary states')
    col = np.arange(len(states), dtype=np.int32)
    supports = []
    for req in reqs:
        ok = np.ones(len(states), dtype=bool)
        for j, v in req:
            ok &= states[:, j] == v
        ids = col[ok]
        if len(ids) != 2**(k - len(req)):
            raise ValueError('Incorrect size of a conditioning set')
        supports.append(ids)
    ptr = np.cumsum([0] + [len(i) for i in supports])
    return csr_matrix((np.ones(ptr[-1]), np.concatenate(supports), ptr),
                      shape=(len(reqs), len(states)))


def fit(counts, A, sizes, tol=TOL, steps=50000, depth=20):
    """Solve c_x = q_x (1 + [A.T @ (m / (A @ q))]_x) on the full grid.

    In logit coordinates the discrepancy between the two sides is the
    gradient of the conditional objective. Its Hessian is strictly negative
    off the constant direction because of the pseudo-record. The basic
    update before normalization maximizes a minorant from the tangents to
    the negative log normalizers (including the empty request). Anderson
    mixing on log request masses accelerates the fixed point. Reject moves
    that reduce the objective beyond roundoff and take the basic step.
    Set depth=0 for plain fixed-point iteration.
    """
    if counts.sum() != sizes.sum() or np.any(counts < 0) or np.any(sizes <= 0):
        raise ValueError('Invalid counts')
    c = counts.astype(np.float64) + 1.0 / len(counts)
    pooled = c / c.sum()
    q = pooled
    def evaluate(p):
        z = A @ p
        return z, float(c @ np.log(p) - sizes @ np.log(z))

    z, start = evaluate(q)
    log_likelihood = start
    history = []
    resets = 0
    for iteration in range(steps + 1):
        factor = 1.0 + A.T @ (sizes / z)
        residual = float(np.abs(q * factor / c - 1).max())
        if residual <= tol:
            if not (np.all(q > 0) and abs(q.sum() - 1.) < 1e-12):
                raise ArithmeticError('Invalid joint')
            diagnostics = dict(iterations=iteration, relative_residual=residual,
                               depth=depth, restarts=resets,
                               likelihood_gain=log_likelihood - start,
                               states=len(c), seen_states=int(np.count_nonzero(counts)),
                               requests=len(sizes), n=int(sizes.sum()), min_mass=float(q.min()))
            return {'pooled': pooled, 'conditional': q}, diagnostics
        basic = c / factor
        basic /= basic.sum()
        basic_z = A @ basic
        proposal, new_z = basic, basic_z
        if depth:
            y = np.log(basic_z)
            r = y - np.log(z)
            if history:
                # Mix in the smaller request space. Map back to the full
                # joint by another fixed-point step, then test stationarity
                # on every state, including those never sampled.
                diff = np.column_stack([prev_r - r for _, prev_r in history])
                coef = np.linalg.lstsq(diff, -r, rcond=1e-12)[0]
                v = y + sum(w * (prev_y - y) for w, (prev_y, _) in zip(coef, history))
                if np.all(np.isfinite(v)) and np.max(np.abs(v-y)) < 10:
                    proposal = c / (1. + A.T @ (sizes / np.exp(v)))
                    proposal /= proposal.sum()
                    new_z = A @ proposal
            history.append((y, r))
            history = history[-depth:]
        objective = float(c @ np.log(proposal) - sizes @ np.log(new_z))
        allowance = 1e-12 * max(abs(log_likelihood), 1)
        if objective < log_likelihood - allowance:
            proposal = basic
            new_z, objective = evaluate(proposal)
            history.clear()
            resets += 1
        if objective < log_likelihood - allowance or not np.isfinite(objective):
            raise ArithmeticError('Invalid conditional objective')
        q, z, log_likelihood = proposal, new_z, objective
    raise ArithmeticError(f'Fixed point failed to converge, residual {residual}')


def count_records(path, states, reqs, m):
    """Recover complete-state frequencies and check request weights and adherence."""
    k = states.shape[1]
    powers = 1 << np.arange(k)
    code = states @ powers
    if not np.array_equal(np.sort(code), np.arange(len(states))):
        raise ValueError('Invalid enumeration')
    with np.load(path) as src:
        available = {key(json.loads(name)): name for name in src.files}
        if set(available) != set(reqs) or len(src.files) != len(reqs):
            raise ValueError('Expected exactly one pool per training request')
        rows = []
        for req in reqs:
            x = src[available[req]]
            if x.shape != (m, k) or not all((x[:, j] == v).all() for j, v in req):
                raise ValueError(f'Invalid rows for request {req}')
            rows.append(x)
    records = np.concatenate(rows)
    if not np.isin(records, (0, 1)).all():
        raise ValueError('Non-binary observations')
    return np.bincount(records @ powers, minlength=len(states))[code]


def budget(domain, model):
    if domain == 'celeba':
        return 50 if model == 'qwen3-8b' else 150
    return 25


def extract(root, folders):
    from paired import train
    from trees import checked_pool, score, states
    data = {}
    for domain in DOMAINS:
        folder = folders / domain
        path = root / 'repro' / ('results_v2' if domain == 'celeba' else 'results_v2_'+domain)
        edges, val, strict, _ = protocol(folder)
        ids = np.flatnonzero(strict).tolist()
        if (read(path/'edges_test.json') != edges or
                read(path/'edges_validation.json') != read(folder/'edges_validation.json')):
            raise ValueError('Manifest mismatch')
        attrs = read(folder/'attrs_selected.json')
        grid = states(len(attrs))
        reqs = sorted(val)
        A = incidence(grid, reqs)
        n = 1000 if domain == 'celeba' else 500
        data[domain] = dict(ids=ids, teacher_records_per_parent=n, models={})
        for model in LLMS:
            m = budget(domain, model)
            prefix = f'llm_plans_{model}_'
            counts = count_records(path/(prefix+'validation.npz'), grid, reqs, m)
            laws, diag = fit(counts, A, np.full(len(reqs), m, dtype=float))
            print(domain, model, diag, flush=True)
            # Neither counts nor the optimizer can access test records or population labels.
            test = checked_pool(path/(prefix+'test.npz'), {key(edges[i]['coarse']) for i in ids},
                                n, len(attrs), False)
            population = train(root, domain, attrs)
            law = np.column_stack([laws['pooled'], laws['conditional']])
            rows = np.stack([score(law, grid, edges[i], test[key(edges[i]['coarse'])], population)
                             for i in ids])
            data[domain]['models'][model] = dict(records=int(counts.sum()), diagnostics=diag,
                                                pooled=rows[:, 0].tolist(),
                                                conditional=rows[:, 1].tolist())
    with gzip.open(FILE, 'wt') as f:
        json.dump(data, f, allow_nan=False, separators=(',', ':'))


def summarize(folders):
    from paired import ci, weights
    from trees import METRICS
    with gzip.open(FILE, 'rt') as f:
        data = json.load(f)
    out = {}
    for domain in DOMAINS:
        edges, val, strict, group = protocol(folders/domain)
        ids = np.flatnonzero(strict).tolist()
        assert data[domain]['ids'] == ids
        assert data[domain]['teacher_records_per_parent'] == (1000 if domain == 'celeba' else 500)
        k = len(read(folders/domain/'attrs_selected.json'))
        w = weights(group[strict])
        out[domain] = {}
        for model in LLMS:
            saved = data[domain]['models'][model]
            diag = saved['diagnostics']
            assert diag['requests'] == len(val) and diag['states'] == 2**k
            assert diag['n'] == saved['records'] == len(val) * budget(domain, model)
            assert 0 < diag['seen_states'] <= min(2**k, diag['n'])
            assert 0 <= diag['relative_residual'] <= TOL and diag['min_mass'] > 0
            assert diag['likelihood_gain'] >= -1e-8
            rows = {arm: np.array(saved[arm]) for arm in ('pooled', 'conditional')}
            for x in rows.values():
                assert x.shape == (len(ids), len(METRICS))
                assert np.all(np.isfinite(x)) and np.all(x >= -1e-12)
                assert np.all(x[:, :5] <= 1+1e-12)
                assert np.all(x[:, 3] >= [3/(k-len(edges[i]['coarse']))-1e-12 for i in ids])
                np.testing.assert_allclose(x[:, 2]*x[:, 3], x[:, 4], atol=1e-12, rtol=0)
            rows['delta'] = rows['conditional'] - rows['pooled']
            result = {arm: {metric: ci(v.mean(), w @ v) for metric, v in zip(METRICS, x.T)}
                      for arm, x in rows.items()}
            result['diagnostics'] = diag
            out[domain][model] = result
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path, default=Path('grid.json'))
    args = parser.parse_args()
    if args.extract:
        extract(args.extract, args.protocol)
    args.output.write_text(json.dumps(summarize(args.protocol), indent=2, allow_nan=False) + '\n')
