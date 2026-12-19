"""Check the binary mixture decomposition on SDXL-Turbo reader outputs.

From the release root, with Python 3.9+ and NumPy:
    python analysis/render_identity.py --protocol code/protocol --output out.json
    python analysis/render_identity.py --extract ROOT --output out.json

ROOT contains repro/results_v2* and repro/runs_v2*. Extraction refreshes
render_scores.csv.gz. Only aggregated counts and moments leave each edge.
The first command replays the estimates and paired bootstrap without weights,
model calls, plan records or image arrays. Intervals use unscaled units.
"""

import argparse
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path

import paired
import numpy as np

SCORES = Path(__file__).with_name('render_scores.csv.gz')
MOMENTS = ('cc', 'aa', 'bb', 'ab', 'ca', 'cb', 'stream_target')
HEADER = ('domain', 'model', 'edge', 'component', 'n', 'n0', 'n1', 'p', 't', *MOMENTS)
METRICS = ('observed', 'predicted', 'residual', 'branch_contrast', 'internal', 'stream_target')


def probability(log_pi, logits, e):
    """Exact fitted plan probability for the refinement, without reading pixels."""
    idx, values = zip(*[(int(j), v) for j, v in e['coarse'].items()])
    lp = log_pi - np.logaddexp(0., logits[:, idx] * (1 - 2 * np.array(values))).sum(1)
    posterior = np.exp(lp - np.logaddexp.reduce(lp))
    return float(posterior @ np.exp(-np.logaddexp(0., -logits[:, e['refinement_factor']])))


def dot(x, y):
    return float(np.mean(np.sum(x*y, axis=1)))


def self_collision(x, n):
    if n < 2:
        raise ValueError('At least two observations per stratum are needed for the collision estimate')
    return (n*dot(x, x) - 1)/(n - 1)


def moments(parent, first, second, group, triples):
    """Averages over triples of unbiased squared norms and group inner products."""
    pool = np.concatenate((first, second))
    sets = (parent, pool[~group], pool[group])
    c, a, b = [paired.hist(x, triples) for x in sets]
    cc, aa, bb = [self_collision(h, len(x)) for h, x in zip((c, a, b), sets)]
    # Original, unstratified S2 from paired.py. Its expectation is unconditional.
    u, v = [paired.hist(x, triples) for x in (first, second)]
    stream_target = cc + dot(u, v) - dot(c, u+v)
    return cc, aa, bb, dot(a, b), dot(c, a), dot(c, b), stream_target


def extract(root):
    for domain in paired.DOMAINS:
        suffix = '' if domain == 'celeba' else '_' + domain
        rs = root / 'repro' / ('results_v2' + suffix)
        runs = root / 'repro' / ('runs_v2' + suffix)
        edges, _, keep, component = paired.protocol(rs)
        k = len(paired.read(runs / 'attrs_selected.json'))
        n = 500 if domain == 'celeba' else 250
        for model in paired.LLMS:
            with np.load(runs / f'mixture_{model}_distilled.npz') as fit:
                lp, logits = fit['log_pi'].astype(float), fit['logit_t'].astype(float)
            assert logits.shape == (len(lp), k)
            arm = model + '_dist'
            with np.load(rs / f'plans_{arm}.npz') as plans:
                for i in np.flatnonzero(keep):
                    e = edges[i]
                    t = e['q_r1']
                    p = probability(lp, logits, e)
                    r = int(e['refinement_factor'])
                    cols = sorted(set(range(k)) - set(map(int, e['coarse'])))
                    triples = np.array(list(combinations(cols, 3)))
                    # These labels identify the prompt branch. The reader's r is never used to assign it.
                    z = np.concatenate([plans[f'e{i}_rv{j}'] for j in (1, 2)]).astype(bool)
                    assert z.shape == (2*n,) and z.sum() >= 2 and (~z).sum() >= 2
                    for j, group in enumerate(np.split(z, 2), 1):
                        assert np.array_equal(group, plans[f'e{i}_mix{j}'][:, r])
                    path = rs / f'img_{paired.SD}_{arm}' / f'edge{i:03d}.npz'
                    with np.load(path) as f:
                        streams = [f['dec_' + key] for key in ('coarse', 'mix1', 'mix2')]
                    assert all(x.shape == (n, k) and np.isin(x, (0, 1)).all() for x in streams)
                    yield (domain, model, i, component[i], n, int((~z).sum()), int(z.sum()), p, t,
                           *moments(*streams, z, triples))


def estimate(row):
    cc, aa, bb, ab, ca, cb, stream = [float(row[j]) for j in MOMENTS]
    p, t = float(row['p']), float(row['t'])

    def squared(w):
        return cc + (1-w)**2*aa + w*w*bb + 2*w*(1-w)*ab - 2*((1-w)*ca + w*cb)

    contrast = aa + bb - 2*ab
    predicted = (p-t)**2*contrast
    observed = squared(t)
    return [observed, predicted, observed - predicted, contrast, squared(p), stream]


def summarize(data, keep):
    # Shared row-level noise and branch labels across teachers require joint resampling.
    rows = [v for i, v in sorted(data.items()) if i in keep]
    components = np.array([row['component'] for row in rows])
    w = paired.weights(components)
    matrices = {m: np.array([row[m] for row in rows]) for m in paired.LLMS}
    matrices['teacher_mean'] = np.mean(list(matrices.values()), axis=0)
    result = {'pairs': len(rows), 'components': int(len(set(components))),
              'smallest_branch': min(row['minimum'] for row in rows)}
    for model, x in matrices.items():
        draws = w @ x
        result[model] = {key: paired.ci(x[:, j].mean(), draws[:, j]) for j, key in enumerate(METRICS)}
    return result


def replay(folder=None):
    groups = {d: {} for d in paired.DOMAINS}
    checks = {d: paired.protocol(folder/d) for d in groups} if folder else {}
    with gzip.open(SCORES, 'rt') as stream:
        for row in csv.DictReader(stream):
            domain, model = row['domain'], row['model']
            i, g, n, n0, n1 = [int(row[j]) for j in ('edge', 'component', 'n', 'n0', 'n1')]
            assert model in paired.LLMS and n == (500 if domain == 'celeba' else 250)
            assert n0 + n1 == 2*n and min(n0, n1) >= 2
            p, t = float(row['p']), float(row['t'])
            assert 0 <= p <= 1 and 0 < t < 1
            if folder:
                edges, _, mask, component = checks[domain]
                assert mask[i] and component[i] == g and abs(edges[i]['q_r1'] - t) < 1e-12
            # plans.py uses this schedule across all arms. Counts, unlike outcomes, are shared.
            assert int((np.random.default_rng([i, 99]).random(2*n) < t).sum()) == n1
            target = groups[domain].setdefault(i, {'component': g, 'minimum': min(n0, n1)})
            assert target['component'] == g and target['minimum'] == min(n0, n1)
            assert model not in target
            target[model] = estimate(row)
            assert np.isfinite(target[model]).all()
    result = {}
    for domain, data in groups.items():
        expected = set(np.flatnonzero(checks[domain][2])) if folder else set(data)
        assert set(data) == expected
        result[domain] = {'disjoint': summarize(data, expected),
                          'min20': summarize(data, {i for i in data if data[i]['minimum'] >= 20})}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('render_identity.json'))
    args = parser.parse_args()
    if args.extract:
        scores = list(extract(args.extract))
        with gzip.open(SCORES, 'wt') as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            writer.writerows(scores)
    out = replay(args.protocol)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
