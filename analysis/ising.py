"""Fit matched pairwise Ising joints and evaluate exact conditional laws on CPU.

python analysis/ising.py --protocol code/protocol --output ising.json
python analysis/ising.py --refit --protocol code/protocol --output ising.json
python analysis/ising.py --extract PROJECT_ROOT --protocol code/protocol --output ising.json

Default replay uses per-parent scores. --refit re-estimates both models from
planner_counts.json.gz and checks all five metrics computable without labels.
--extract also evaluates against the benchmark training populations and
regenerates ising_scores.json.gz. No population records are used for fitting.
"""
import argparse
import gzip
import json
from pathlib import Path
import counts
import grid
import numpy as np
from paired import DOMAINS, LLMS, ci, protocol, read, train, weights
import trees

FILE = Path(__file__).with_name('ising_scores.json.gz')
ARMS = ('pooled', 'conditional')
METRICS = counts.METRICS + ('fidelity', 'target_nll')
LAMBDA = 1.0
TOL = 1.e-6


def features(states):
    """Single spins followed by all distinct spin pairs in lexicographic order."""
    spins = 2. * states - 1.
    i, j = np.triu_indices(spins.shape[1], 1)
    return np.ascontiguousarray(np.column_stack([spins, spins[:, i] * spins[:, j]]))


def terms(theta, phi, c, incidence, sizes, hessian=False):
    """Total negative log likelihood plus lambda/2 times the squared norm.

    The Hessian is a sum of within-request covariance matrices of the
    features, weighted by request counts, plus lambda times the identity.
    For pooled fitting use a single empty request with all records.
    """
    z = phi @ theta
    z -= z.max()
    mass = np.exp(z)
    if incidence is None:
        total = mass.sum()
        expected = mass * (c.sum() / total)
        logs = c.sum() * np.log(total)
    else:
        totals = incidence @ mass
        expected = mass * (incidence.T @ (sizes / totals))
        logs = sizes @ np.log(totals)
    value = logs - c @ z + .5 * LAMBDA * (theta @ theta)
    gradient = phi.T @ (expected - c) + LAMBDA * theta
    if not hessian:
        return value, gradient
    second = phi.T @ (expected[:, None] * phi)
    if incidence is None:
        mu = phi.T @ (mass / total)
        second -= c.sum() * np.outer(mu, mu)
    else:
        mu = (incidence @ (mass[:, None] * phi)) / totals[:, None]
        second -= mu.T @ (sizes[:, None] * mu)
    return value, gradient, second + LAMBDA * np.eye(len(theta))


def fit(phi, c, incidence, sizes):
    """BFGS from zero followed by damped exact Newton steps to stationarity."""
    from scipy.optimize import minimize
    n = c.sum()
    if n != sizes.sum() or np.any(c < 0):
        raise ValueError('Invalid count totals')
    def scaled(theta):
        value, g = terms(theta, phi, c, incidence, sizes)
        return value / n, g / n
    warm = minimize(scaled, np.zeros(phi.shape[1]), jac=True, method='BFGS',
                    options={'maxiter': 1000, 'gtol': 1e-7})
    theta = warm.x
    for step in range(20):
        value, g = terms(theta, phi, c, incidence, sizes)
        residual = np.linalg.norm(g)
        if residual <= TOL:
            z = phi @ theta
            p = np.exp(z-z.max())
            p /= p.sum()
            if not (np.all(p > 0) and abs(p.sum()-1.) < 1e-12):
                raise ArithmeticError('Nonpositive joint')
            diag = dict(n=int(n), parameters=len(theta), penalty=LAMBDA, loss=float(value),
                        gradient_norm=float(residual), bfgs_steps=warm.nit, newton_steps=step)
            return p, diag
        H = terms(theta, phi, c, incidence, sizes, True)[2]
        delta = np.linalg.solve(H, g)
        for j in range(32):
            proposal = theta - delta * 2.**(-j)
            new = terms(proposal, phi, c, incidence, sizes)[0]
            if new <= value - 1e-4 * (g @ delta) * 2.**(-j) + 1e-12 * abs(value):
                theta = proposal
                break
        else:
            raise ArithmeticError('Newton line search failed')
    raise ArithmeticError(f'Gradient norm {residual} above tolerance')


def refit(folders, root=None):
    data = json.loads(gzip.decompress(counts.FILE.read_bytes()))
    output = {}
    for d in DOMAINS:
        attrs = read(folders/d/'attrs_selected.json')
        k = len(attrs)
        states = trees.states(k)
        phi = features(states)
        edges, val, strict, _ = protocol(folders/d)
        ids = np.flatnonzero(strict).tolist()
        A = grid.incidence(states, sorted(val))
        output[d] = dict(ids=ids, models={})
        for m in LLMS:
            rec = data[d][m]
            c = counts.unpack(rec['fit'], k)
            sizes = np.full(len(val), grid.budget(d, m), dtype=float)
            laws, diagnostics = zip(fit(phi, c, None, sizes), fit(phi, c, A, sizes))
            law = np.column_stack(laws)
            # All optimizations finish before any held-out or population data enter scoring.
            if root is not None:
                population = train(root, d, attrs)
                pop = np.bincount(population @ (1 << np.arange(k)), minlength=len(states))
            rows = []
            for i in ids:
                e = edges[i]
                test = counts.unpack(rec['test'][str(i)], k)
                if test.sum() != (1000 if d == 'celeba' else 500):
                    raise ValueError('Invalid teacher test sample size')
                row = counts.score(law, states, e, test)
                if root is not None:
                    target = pop.copy()
                    for j, x in trees.key(e['coarse']):
                        target[states[:, j] != x] = 0
                    rate = target @ states[:, e['refinement_factor']] / target.sum()
                    if target.sum() != e['support'] or abs(rate-e['q_r1']) > 1.e-12:
                        raise ValueError('Population disagrees with protocol')
                    row = np.column_stack([row, counts.score(law, states, e, target)[:, :2]])
                rows.append(row)
            scores = np.stack(rows)
            output[d]['models'][m] = dict(diagnostics=dict(zip(ARMS, diagnostics)),
                **{arm: scores[:, j].tolist() for j, arm in enumerate(ARMS)})
            print(d, m, 'gradient norms', [f"{a['gradient_norm']:.2g}" for a in diagnostics],
                  'conditional minus pooled', scores.mean(0)[1]-scores.mean(0)[0], flush=True)
    return output


def summarize(folders, data, fresh=None):
    out = {}
    for d in DOMAINS:
        edges, val, strict, group = protocol(folders/d)
        ids = np.flatnonzero(strict).tolist()
        if data[d]['ids'] != ids:
            raise ValueError('Disjoint request mismatch')
        k = len(read(folders/d/'attrs_selected.json'))
        w = weights(group[strict])
        out[d] = {}
        for m in LLMS:
            saved = data[d]['models'][m]
            rows = {a: np.asarray(saved[a]) for a in ARMS}
            for arm, x in rows.items():
                diag = saved['diagnostics'][arm]
                assert diag['gradient_norm'] <= TOL and diag['penalty'] == LAMBDA
                assert diag['n'] == len(val) * grid.budget(d, m)
                assert diag['parameters'] == k*(k+1)//2
                assert x.shape == (len(ids), len(METRICS)) and np.isfinite(x).all()
                assert np.all(x >= -1.e-12) and np.all(x[:, [0,2,3,4,5]] <= 1.+1.e-12)
                np.testing.assert_allclose(x[:, 2]*x[:, 3], x[:, 4], atol=1.e-12, rtol=0)
                if fresh is not None:
                    np.testing.assert_allclose(fresh[d]['models'][m][arm],
                                               x[:, :len(counts.METRICS)], rtol=0, atol=1.e-6)
            rows['delta'] = rows['conditional'] - rows['pooled']
            result = {arm: {name: ci(v.mean(), w @ v) for name, v in zip(METRICS, x.T)}
                      for arm, x in rows.items()}
            result['diagnostics'] = saved['diagnostics']
            out[d][m] = result
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=grid.PROTOCOL)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--extract', type=Path)
    source.add_argument('--refit', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('ising.json'))
    args = parser.parse_args()
    if args.extract:
        records = refit(args.protocol, args.extract)
        payload = json.dumps(records, allow_nan=False, separators=(',', ':')).encode()
        FILE.write_bytes(gzip.compress(payload, mtime=0))
    fresh = refit(args.protocol) if args.refit else None
    result = summarize(args.protocol, json.loads(gzip.decompress(FILE.read_bytes())), fresh)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
