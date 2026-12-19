"""Frozen transfer from population sampling to caption expansion.

    python analysis/transfer.py --protocol code/protocol --output transfer.json
    python analysis/transfer.py --extract PROJECT_ROOT --fits FIT_DIR --output transfer.json

FIT_DIR holds the paired population-instruction mixtures from refit.py.
Extraction reads accepted test plans from the two instructions. It never
loads upsample training records or fits. Replay uses NumPy and the supplied
score files. No benchmark labels, fitting or sampling are needed.

This retrospective comparison concerns the accepted, clamped output of each
instruction. Both the role and task text change. The runs differ in rejection
rates and random draws. The AwA2 upsample pool also used two generation shards.
Intervals quantify request variation conditional on the archived streams.
"""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path

from paired import DOMAINS, ci, protocol, read, weights
import numpy as np
import refit_stats
import trees

FILE = Path(__file__).with_name('transfer_scores.json.gz')
PROTOCOL = Path(__file__).resolve().parents[1] / 'code/protocol'
MODELS = {d: ('llama3.1-8b',) for d in DOMAINS}
MODELS['celeba'] = ('qwen2.5-3b', 'llama3.1-8b')
SEEDS, ARMS = refit_stats.SEEDS, refit_stats.ARMS
METRICS = ('teacher', 'teacher_nll')
INSTRUCTIONS = ('population', 'upsample')
N = 500
FAMILY = sum(map(len, MODELS.values())) * len(METRICS)


def frozen_laws(fits, domain, model, capacity, states):
    """Enumerate each fitted joint before scoring, in seed-major order."""
    laws = []
    for seed in SEEDS:
        with np.load(fits / f'{domain}_{model}_seed{seed}.npz') as z:
            if not (z['seed'] == seed and z['steps'] == 4000 and
                    z['batch'] == 16384 and z['lr'] == .05):
                raise ValueError('Wrong paired fit')
            for arm in ARMS:
                lp, theta = z[arm+'_log_pi'], z[arm+'_logits']
                if theta.shape != (capacity, states.shape[1]) or lp.shape != (capacity,):
                    raise ValueError('Wrong mixture dimension')
                offset = lp - np.logaddexp(0., theta).sum(1)
                p = np.concatenate([np.exp(x @ theta.T + offset).sum(1)
                                    for x in np.array_split(states, len(states)//1024)])
                if not np.all(p > 0.) or abs(p.sum()-1.) > 1e-10:
                    raise ArithmeticError('Invalid joint law')
                laws.append(p)
    return np.column_stack(laws)


def score(laws, states, req, samples):
    """Teacher TV on open triples and conditional log loss on complete states."""
    fixed, vals = zip(*req)
    free = sorted(set(range(states.shape[1])).difference(fixed))
    subset = (states[:, fixed] == vals).all(1)
    p = laws[subset]
    p /= p.sum(0)
    # The subset retains little-endian ordering on the open coordinates.
    empirical = []
    for rows in samples:
        codes = rows[:, free] @ (1 << np.arange(len(free)))
        empirical.append(np.bincount(codes, minlength=len(p))/len(rows))
    triples = np.array(list(combinations(range(len(free)), 3)))
    tables = trees.projection(np.column_stack([p, *empirical]), triples)
    fitted, teacher = tables[:p.shape[1]], tables[p.shape[1]:]
    tv = trees.distance(fitted[None, ...], teacher[:, None, ...])
    nll = -np.asarray(empirical) @ np.log(p)
    return np.stack([tv, nll], axis=-1).reshape(len(samples), len(SEEDS), len(ARMS), 2)


def extract(root, fits, folders):
    data = {}
    for d, models in MODELS.items():
        edges, _, keep, _ = protocol(folders/d)
        ids = np.flatnonzero(keep).tolist()
        parents = [trees.key(edges[i]['coarse']) for i in ids]
        if len(set(parents)) != len(ids):
            raise ValueError('Duplicate parent')
        suffix = '' if d == 'celeba' else '_'+d
        path = root / 'repro' / ('results_v2'+suffix)
        attrs = read(folders/d/'attrs_selected.json')
        if (read(path/'edges_test.json') != edges or
                read(path/'edges_validation.json') != read(folders/d/'edges_validation.json') or
                read(root/'repro'/('runs_v2'+suffix)/'attrs_selected.json') != attrs):
            raise ValueError('Protocol mismatch')
        k = len(attrs)
        capacity = read(folders/d/'capacity.json')['selected_C']
        states = trees.states(k)
        data[d] = dict(ids=ids, n=N, seeds=list(SEEDS), models={})
        for m in models:
            laws = frozen_laws(fits, d, m, capacity, states)
            n_population = 1000 if d == 'celeba' else N
            pop = trees.checked_pool(path/f'llm_plans_{m}_test.npz', set(parents),
                                     n_population, k, False)
            up = trees.checked_pool(path/f'llm_plans_{m}_upsample_test.npz', set(parents),
                                    N, k, False)
            # Use the first 500 accepted records for *both* instruction scores.
            # The full 1,000 on CelebA only check against the prior evaluation.
            names = INSTRUCTIONS + (('population_full',) if d == 'celeba' else ())
            rows = []
            for req in parents:
                samples = [pop[req][:N], up[req]]
                if d == 'celeba':
                    samples.append(pop[req])
                rows.append(score(laws, states, req, samples))
            array = np.stack(rows, axis=3)   # instruction, seed, arm, parent, metric
            data[d]['models'][m] = {name: dict(zip(ARMS, array[i].transpose(1,0,2,3).tolist()))
                                    for i, name in enumerate(names)}
            print(d, m, len(ids), 'parents, conditional minus pooled',
                  (array[:2, :, 1] - array[:2, :, 0]).mean(axis=(1, 2)), flush=True)
    return data


def interval(x, w, alpha=.05):
    """Average seeds within a request before any resampling."""
    per_request = x.mean(0)
    return {name: ci(v.mean(), w @ v, alpha) for name, v in zip(METRICS, per_request.T)}


def contrast(delta, w):
    return dict(delta=interval(delta, w), simultaneous=interval(delta, w, .05/FAMILY),
                delta_by_seed=dict(zip(METRICS, delta.mean(1).T.tolist())))


def summarize(data, folders):
    # This independent check uses the original population sample size only.
    prior = json.loads(gzip.decompress(refit_stats.FILE.read_bytes()))
    cols = [refit_stats.METRICS.index(m) for m in METRICS]
    results = {}
    for d, models in MODELS.items():
        _, _, keep, group = protocol(folders/d)
        ids = np.flatnonzero(keep).tolist()
        entry = data[d]
        if (entry['ids'] != ids or prior[d]['ids'] != ids or entry['n'] != N or
                entry['seeds'] != list(SEEDS) or set(entry['models']) != set(models)):
            raise ValueError('Mismatched transfer scores')
        w = weights(group[keep])
        results[d] = {}
        for model in models:
            block = entry['models'][model]
            report = dict(pairs=len(ids), groups=len(np.unique(group[keep])), n=N)
            checks, err = 0, 0.
            for arm in ARMS:
                baseline = np.asarray(block.get('population_full', block['population'])[arm])
                expected = np.asarray(prior[d]['models'][model][arm])[:, :, cols]
                np.testing.assert_allclose(baseline, expected, atol=1e-10, rtol=0, equal_nan=False)
                checks += expected.size
                err = max(err, float(np.max(np.abs(baseline-expected))))
            report['population_check'] = dict(values=checks, max_abs_error=err)
            deltas = {}
            for name in INSTRUCTIONS:
                scores = {a: np.asarray(block[name][a]) for a in ARMS}
                for x in scores.values():
                    if (x.shape != (len(SEEDS), len(ids), len(METRICS)) or not np.isfinite(x).all()
                            or np.any(x < 0) or np.any(x[..., 0] > 1.)):
                        raise ValueError('Invalid TV or NLL')
                deltas[name] = scores['conditional'] - scores['pooled']
                report[name] = {arm: interval(x, w) for arm, x in scores.items()}
                report[name].update(contrast(deltas[name], w))
            # Three separate families of five settings times two metrics.
            # A positive interaction means the conditional fit loses ground.
            report['interaction'] = contrast(deltas['upsample'] - deltas['population'], w)
            results[d][model] = report
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--fits', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if bool(args.extract) != bool(args.fits):
        parser.error('Specify --extract PROJECT_ROOT and --fits FIT_DIR together')
    if args.extract:
        scores = extract(args.extract, args.fits, args.protocol)
        summarize(scores, args.protocol)
        payload = json.dumps(scores, allow_nan=False, separators=(',', ':')).encode()
        FILE.write_bytes(gzip.compress(payload, mtime=0))
    summary = summarize(json.loads(gzip.decompress(FILE.read_bytes())), args.protocol)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
