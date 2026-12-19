"""Simultaneous request-bootstrap intervals for the four distance columns of Table 2.

All 55 matched model comparisons enter the family before choosing column leaders.
The reported intervals condition on the observed planners, runs and fitted models.
Only Python and NumPy are needed to replay the 220 contrasts.
"""
import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path
import numpy as np

import paired
import trees
import grid
import ising
import interactions
import refit_stats
import backoff
from channel import save

METHODS = (
    ('Independent', trees.SCORES, 'independent'),
    ('Chow–Liu', trees.SCORES, 'tree'),
    ('Pooled Ising', ising.FILE, 'pooled'),
    ('Conditional Ising', ising.FILE, 'conditional'),
    ('Pooled order 3', interactions.FILE, 'pooled'),
    ('Conditional order 3', interactions.FILE, 'conditional'),
    ('Pooled table', grid.FILE, 'pooled'),
    ('Conditional table', grid.FILE, 'conditional'),
    ('Pooled mixture', refit_stats.FILE, 'pooled'),
    ('Conditional mixture', refit_stats.FILE, 'conditional'),
    ('Mixture + 10% tree', backoff.FILE, '0.10'))
KEYS = ('teacher', 'fidelity', 'teacher_nll', 'target_nll')
SEED = 20261212


def domain_rows(data, dom, ids):
    """One vector per retained edge. Seed and planner variation stay paired."""
    rows = []
    for _, filename, arm in METHODS:
        block = data[filename][dom]
        fields = ising.METRICS if filename in (ising.FILE, interactions.FILE) else trees.METRICS
        cols = [fields.index(k) for k in KEYS]
        values = []
        for model in paired.LLMS:
            group = block['models'][model] if 'models' in block else block[model]
            assert (block['ids'] if 'ids' in block else group['ids']) == ids
            score = np.asarray(group[arm], dtype=float)
            if filename == refit_stats.FILE:
                assert score.shape[0] == 5
                score = score.mean(axis=0)
            # Backoff scores are already averaged across the five matched seeds.
            assert score.ndim == 2 and score.shape[0] == len(ids)
            values.append(score[:, cols])
        rows.append(np.mean(values, axis=0))
    out = np.stack(rows, axis=1)
    assert np.isfinite(out).all() and np.min(out) >= 0
    return out


def compare(protocol):
    rng = np.random.default_rng(SEED)
    files = {f for _,f,_ in METHODS}
    data = {f:json.loads(gzip.decompress(f.read_bytes())) for f in files}
    shape = (len(METHODS), len(KEYS))
    point = np.zeros(shape)
    draws = np.zeros((paired.B,)+shape)
    for dom in paired.DOMAINS:
        _, _, keep, groups = paired.protocol(protocol/dom)
        x = domain_rows(data, dom, np.flatnonzero(keep).tolist())
        clusters, inv = np.unique(groups[keep], return_inverse=True)
        k = len(clusters)
        # A fresh independent draw for each domain. Hold every column paired.
        w = rng.multinomial(k, np.full(k,1/k), size=paired.B)[:,inv]
        w = w / w.sum(1, keepdims=True)
        point += x.mean(0) / len(paired.DOMAINS)
        draws += (w @ x.reshape(len(x),-1)).reshape(draws.shape) / len(paired.DOMAINS)
    maxima = np.zeros(paired.B)
    spreads = {}
    for i,j in combinations(range(len(METHODS)),2):
        centered = draws[:,i] - draws[:,j] - (point[i]-point[j])
        sd = centered.std(axis=0, ddof=1)
        assert np.min(sd) > 0
        spreads[i,j] = sd
        maxima = np.maximum(maxima, np.max(np.abs(centered)/sd, axis=1))
    critical = float(np.quantile(maxima,.95,method='higher'))
    names = [v[0] for v in METHODS]
    pairs = []
    for (i,j),sd in spreads.items():
        change = point[i]-point[j]
        ci = np.stack((change, change-critical*sd, change+critical*sd),axis=1)
        pairs.append(dict(first=names[i],second=names[j],intervals=dict(zip(KEYS,ci.tolist()))))
    assert len(pairs)*len(KEYS)==220 and (maxima<=critical).mean()>=.95
    return dict(seed=SEED,replicates=paired.B,contrasts=220,critical=critical,
                direction='first minus second',scores={m:dict(zip(KEYS,v.tolist())) for m,v in zip(names,point)},pairs=pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=grid.PROTOCOL)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result = compare(args.protocol)
    save(args.output, (json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
