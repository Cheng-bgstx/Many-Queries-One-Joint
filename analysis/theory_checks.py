"""Recalculate the analytic plan discrepancies, validation coverage and calibration.

python theory_checks.py --protocol /path/to/code/protocol   # replay the exact table from scalar scores
OPENBLAS_NUM_THREADS=1 python theory_checks.py /path/to/repro --output results.json
Pass --export to the second command to refresh the scalar scores.
Reads existing results_v2* and runs_v2* only. Needs Python >=3.9 and NumPy.
All expectations for the saved Bernoulli mixtures are finite sums. The seeded
perturbations below reconstruct the models from estimator_calibration.py.
The script does not train, call a teacher, or generate any new plans or images.
"""

import argparse
import csv
import gzip
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

SCALARS = Path(__file__).with_name('exact_scores.json.gz')
MODELS = ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b')
CELLS = np.array(list(product(range(2), repeat=3)))


def load(path):
    return json.loads(path.read_text())


def requests(e):
    s = {int(k): v for k, v in e['coarse'].items()}
    return (s, {**s, e['refinement_factor']: 0}, {**s, e['refinement_factor']: 1})


def key(ev):
    return tuple(sorted((int(k), v) for k, v in ev.items()))


def design(rs, runs, edges):
    val = {key(s) for e in load(rs / 'edges_validation.json') for s in requests(e)}
    test = {key(s) for e in edges for s in requests(e)}
    pools = {}
    for f in sorted(rs.glob('llm_plans_*_validation.npz')):
        name = f.name[len('llm_plans_'):-len('_validation.npz')]
        with np.load(f) as data:
            assert {key(json.loads(k)) for k in data.files} == val
            assert len(data.files) == len(val)
        meta = load(runs / f'mixture_{name}_distilled.json')
        assert meta['requests'] == len(val)
        pools[name] = {'C': meta['C'], 'm': meta['samples'] / len(val)}
    assert set(MODELS) <= pools.keys()
    k = len(load(runs / 'attrs_selected.json'))
    both = [a for a in range(k) if all(((a, v),) in val for v in (0, 1))]
    assert len(both) >= 2  # complete singleton splits on two coordinates imply connectivity
    ids = [e['id'] for e in edges if all(key(s) not in val for s in requests(e))]
    return dict(validation=len(val), test=len(test), intersection=len(val & test),
                coarse_overlap=sum(key(e['coarse']) in val for e in edges),
                pairs=len(edges), disjoint_pairs=len(ids), disjoint_ids=ids,
                both_singletons=both, validation_pools=pools)


def tables(log_pi, logits, edges):
    """Return histograms for all open triples given parent and two children.

    Reweight components by all observations. Every child triple containing
    r then gets r clamped to the requested value. Other observed coordinates
    are outside the open triples. Cell order is lexicographic throughout.
    """
    k = logits.shape[1]
    prob = np.exp(-np.logaddexp(0., -logits))
    post = []
    for e in edges:
        for ev in requests(e):
            indices, vals = zip(*ev.items())
            signed = logits[:, indices] * (2 * np.array(vals) - 1)
            lp = log_pi - np.logaddexp(0., -signed).sum(axis=1)
            post.append(np.exp(lp - np.logaddexp.reduce(lp)))
    post = np.array(post)
    triples = np.array(list(combinations(range(k), 3)))
    table = np.ones((len(prob), len(triples), 8))
    for j in range(3):
        p = prob[:, triples[:, j], None]
        table *= np.where(CELLS[:, j], p, 1. - p)
    hist = (post @ table.reshape(len(prob), -1)).reshape(len(edges), 3, len(triples), 8)
    out = []
    for i, e in enumerate(edges):
        r = e['refinement_factor']
        open_j = ~np.isin(triples, list(requests(e)[0])).any(axis=1)
        cols = triples[open_j]
        parent, negative, positive = hist[i][:, open_j, :]
        for j in range(3):
            hit = cols[:, j] == r
            for v, child in enumerate((negative, positive)):
                source = np.ix_(hit, CELLS[:, j] != v)
                dest = np.ix_(hit, CELLS[:, j] == v)
                child[dest] += child[source]
                child[source] = 0.
        assert np.allclose([x.sum(axis=1) for x in (parent, negative, positive)], 1.)
        w = float(post[3 * i] @ prob[:, r])
        assert d(parent, mix(w, negative, positive)) < 1e-10
        assert d(negative, positive) + 1e-10 >= 3 / (k - len(e['coarse']))
        out.append((w, parent, negative, positive))
    return out


def d(a, b):
    return float(np.abs(a - b).sum(axis=1).mean() * .5)


def mix(w, negative, positive):
    return (1. - w) * negative + w * positive


def parameters(path):
    with np.load(path) as q:
        return q['log_pi'].astype(float), q['logit_t'].astype(float)


def calibration(rs, runs, edges):
    lp, logits = parameters(runs / 'mixture_data.npz')
    observed = load(rs / 'estimator_calibration.json')
    out = {}
    for tau in (.5, 1., 3.):
        base = tables(lp, tau * logits, edges)
        for scale in (0., .5, 1.):
            if scale:
                rng = np.random.default_rng(int(scale * 10))
                changed = logits + scale * rng.standard_normal(logits.shape)
                children = tables(lp, tau * changed, edges)
                name = f'incompatible_s{scale}'
            else:
                children = base
                name = 'compatible'
            exact = [d(p, mix(w, c[2], c[3])) for (w, p, _, _), c in zip(base, children)]
            rows = {n: observed[f'tau{tau}|{name}|n{n}'] for n in (100, 250, 500, 2000)}
            out[f'tau{tau}|{name}'] = {
                'exact': float(np.mean(exact)),
                'raw_by_n': {n: row['raw'] for n, row in rows.items()},
                'exlci_by_n': {n: row['exlci'] for n, row in rows.items()}
            }
    return out


def summary(rs, runs, edges, ids, scalars):
    internal = load(rs / 'internal_audit.json')
    metrics = {}
    for model in MODELS:
        result = {}
        for arm in ('expand', 'dist'):
            name = f'{model}_{arm}'
            target = load(rs / f'plan_audit_{name}.json')['rows']
            own = internal[name]['rows']
            assert len(target) == len(own) == len(edges)
            for pair, a, b in zip(edges, target, own):
                assert pair['id'] == a['edge'] == b['edge']
                assert abs(pair['q_r1'] - a['q_r1']) < 1e-10
            for metric, rows in [('internal_exlci3', own), ('target_exlci3', target),
                                 ('fidelity_tv3', target)]:
                result[f'{arm}_{metric}'] = np.array([row[metric] for row in rows])
        lp, logits = parameters(runs / f'mixture_{model}_distilled.npz')
        hist = tables(lp, logits, edges)
        gap = np.array([abs(h[0] - e['q_r1']) for h, e in zip(hist, edges)])
        contrast = np.array([d(h[2], h[3]) for h in hist])
        exact = np.array([d(h[1], mix(e['q_r1'], h[2], h[3])) for h, e in zip(hist, edges)])
        scalars[model] = dict(p=[h[0] for h in hist], D=contrast.tolist(), L=exact.tolist())
        residual = np.abs(exact - gap * contrast)
        assert residual.max() < 1e-10
        result.update(dist_weight_error=gap, dist_contrast=contrast, dist_exact_target=exact)
        metrics[model] = {'max_identity_error': float(residual.max())}
        for label, keep in [('all', slice(None)), ('disjoint', ids)]:
            metrics[model][label] = {k: float(v[keep].mean()) for k, v in result.items()}
    return metrics


def main(root, export=False):
    output, scalars = {}, {}
    for name in ('celeba', 'cub', 'sun', 'awa2'):
        suffix = '' if name == 'celeba' else '_' + name
        rs, runs = root / ('results_v2' + suffix), root / ('runs_v2' + suffix)
        edges = load(rs / 'edges_test.json')
        assert [e['id'] for e in edges] == list(range(len(edges)))
        design_info = design(rs, runs, edges)
        scalars[name] = {}
        metrics = summary(rs, runs, edges, design_info['disjoint_ids'], scalars[name])
        output[name] = dict(design=design_info, plans=metrics)
        if name == 'celeba':
            output[name]['calibration'] = calibration(rs, runs, edges)
    if export:
        scalars['calibration'] = output['celeba']['calibration']
        with gzip.open(SCALARS, 'wt') as stream:
            json.dump(scalars, stream, allow_nan=False)
    return output


def replay(protocol):
    """Use published edges and per-pair scalar summaries, without requiring private weights."""
    with gzip.open(SCALARS, 'rt') as stream:
        saved = json.load(stream)
    with gzip.open(SCALARS.with_name('plan_scores.csv.gz'), 'rt') as stream:
        scores = {(r['domain'], r['arm'], int(r['edge'])): float(r['target']) for r in csv.DictReader(stream)}
    result = {'calibration': saved.pop('calibration')}
    for domain, models in saved.items():
        folder = protocol / domain
        k = len(load(folder / 'attrs_selected.json'))
        val = {key(s) for e in load(folder / 'edges_validation.json') for s in requests(e)}
        edges = load(folder / 'edges_test.json')
        assert [e['id'] for e in edges] == list(range(len(edges)))
        keep = [e['id'] for e in edges if all(key(s) not in val for s in requests(e))]
        t = np.array([e['q_r1'] for e in edges])
        low = 3. / np.array([k - len(e['coarse']) for e in edges])
        both = [a for a in range(k) if all(((a, v),) in val for v in (0, 1))]
        assert len(both) >= 2
        result[domain] = {'pairs': len(keep), 'both_singletons': len(both)}
        for model in MODELS:
            p, contrast, exact = (np.array(models[model][j]) for j in ('p', 'D', 'L'))
            assert p.shape == t.shape == contrast.shape == exact.shape
            assert np.all((contrast >= low - 1e-10) & (contrast <= 1 + 1e-10))
            assert np.all((p >= 0) & (p <= 1 + 1e-10))
            error = np.abs(p - t)
            residual = np.max(np.abs(exact - error * contrast))
            assert residual < 1e-10
            obs = np.array([scores[domain, model + '_dist', e['id']] for e in edges])
            result[domain][model] = {'abs_error': float(error[keep].mean()), 'D': float(contrast[keep].mean()),
                                      'L': float(exact[keep].mean()), 'Z': float(obs[keep].mean()),
                                      'max_identity_error': float(residual)}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repro', nargs='?', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--export', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if (args.protocol is None) == (args.repro is None) or (args.export and not args.repro):
        parser.error('Provide either --protocol DIR or a repro directory (with optional --export).')
    result = replay(args.protocol) if args.protocol else main(args.repro, args.export)
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')
