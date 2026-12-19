"""Bootstrap plan comparisons from released per-edge statistics or full outputs.

    python plan_stats.py --output plans.json
    python plan_stats.py --extract /path/to/repro --output plans.json
    python plan_stats.py --protocol /path/to/code/protocol --output plans.json

The optional extraction uses the per-pair target and internal audit scores.
This file retains the original measured streams. For the three pooled internal
entries of Table 1 use auxiliary.py, which resamples the saved mixtures.
"""
import argparse
import csv
import gzip
from pathlib import Path
import json
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import paired

FILE = Path(__file__).with_name('plan_scores.csv.gz')


def extract(rs):
    edges, _, strict, component = paired.protocol(rs)
    internal = paired.read(rs / 'internal_audit.json')
    for path in sorted(rs.glob('plan_audit_*.json')):
        audit = paired.read(path)
        arm = audit['arm']
        rows = audit['rows']
        own = internal[arm]['rows'] if arm in internal else None
        assert len(rows) == len(edges)
        if own:
            assert len(own) == len(edges)
        for i, (e, r) in enumerate(zip(edges, rows)):
            assert i == e['id'] == r['edge']
            assert abs(e['q_r1'] - r['q_r1']) < 1e-10
            if own:
                assert own[i]['edge'] == i
                assert abs(own[i]['q_r1'] - r['q_r1']) < 1e-10
            yield [arm, audit['n'], i, int(strict[i]), component[i], r['target_exlci3'],
                   r['fidelity_tv3'], own[i]['internal_exlci3'] if own else '']


def emit(root):
    rows = [['domain', 'arm', 'n', 'edge', 'disjoint', 'component', 'target', 'fid', 'internal']]
    for d in paired.DOMAINS:
        rs = root / ('results_v2' if d == 'celeba' else 'results_v2_' + d)
        rows.extend([d, *row] for row in extract(rs))
    with gzip.open(FILE, 'wt') as stream:
        csv.writer(stream).writerows(rows)


def load(path=FILE, protocol=None):
    scores = {d: {} for d in paired.DOMAINS}
    checks = {d: paired.protocol(protocol/d)[2:] for d in scores} if protocol else {}
    with gzip.open(path, 'rt') as stream:
        for r in csv.DictReader(stream):
            d, a, i = r['domain'], r['arm'], int(r['edge'])
            s, c = int(r['disjoint']), int(r['component'])
            if checks:
                assert checks[d][0][i] == s and checks[d][1][i] == c
            group = scores[d].setdefault(a, dict(n=int(r['n']), strict=[], component=[], metrics={}))
            assert group['n'] == int(r['n']) and len(group['strict']) == i
            group['strict'].append(s)
            group['component'].append(c)
            for metric in ('internal', 'target', 'fid'):
                if r[metric]:
                    group['metrics'].setdefault(metric, []).append(float(r[metric]))
    return scores


def estimates(scores, disjoint):
    base = scores['oracle']
    assert len(base['component']) == 64
    select = np.array(base['strict'], dtype=bool) if disjoint else np.ones(64, bool)
    w = paired.weights(np.array(base['component'])[select])
    out = {}
    values = {}
    for arm, data in scores.items():
        assert data['strict'] == base['strict'] and data['component'] == base['component']
        values[arm] = {metric: np.array(x)[select] for metric, x in data['metrics'].items()}
        for x in values[arm].values():
            assert np.all(np.isfinite(x))
        out[arm] = {'n': data['n']}
    for b in scores:
        if b.endswith('_expand'):
            a = b.removesuffix('_expand') + '_dist'
        elif b.endswith('-pooled_dist'):
            a = b.removesuffix('-pooled_dist') + ('-ours_dist' if b.startswith('oracle') else '_dist')
        elif b == 'anyorder_pq':
            a = 'anyorder_dist'
        else:
            continue
        assert scores[a]['n'] == scores[b]['n']
        values[a + ' - ' + b] = {k: x - values[b][k] for k, x in values[a].items() if k in values[b]}
    for label, metrics in values.items():
        row = out.setdefault(label, {})
        for metric, x in metrics.items():
            draws = w @ x
            row[metric] = paired.ci(x.mean(), draws)
            if ' - ' in label:
                row[metric + '_bonf12'] = paired.ci(x.mean(), draws, .05/12)
    return out


def summarize(scores):
    return {'disjoint': estimates(scores, True), 'all': estimates(scores, False)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('plan_stats.json'))
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--protocol', type=Path)
    args = parser.parse_args()
    if args.extract:
        emit(args.extract)
    results = {d: summarize(scores) for d, scores in load(protocol=args.protocol).items()}
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
