"""Fit paired mixture models without per-request training records.

The full-data log likelihood for this benchmark needs only a pooled histogram
and the fitting masks because every request has the same number of samples.
The same information cannot reconstruct individual stochastic minibatches.
This optional full-batch experiment therefore uses a separate seed-0 protocol.
No fitting step reads a test histogram, the target weights or a prior solution.
"""
import argparse
import gzip
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

import counts
import grid
import trees
from paired import DOMAINS, LLMS, read, protocol
from refit import RATE, STEPS, scores, test_gradient


def optimize(raw, width, requests, capacity, steps, seed=0):
    """Two fits, shared initialization. Each step uses the complete training objective."""
    vx = trees.states(width)[raw > 0]
    xs = torch.as_tensor(vx, dtype=torch.float32)
    freq = torch.as_tensor(raw[raw > 0] / raw.sum(), dtype=torch.float32)
    marks = torch.zeros(len(requests), width)
    obs = torch.zeros_like(marks)
    for j, req in enumerate(requests):
        for k, v in req:
            marks[j, k] = v
            obs[j, k] = 1
    init = torch.randn(capacity, width, generator=torch.Generator().manual_seed(seed))
    laws = []
    for conditional in (False, True):
        a = torch.zeros(capacity, requires_grad=True)
        b = init.clone().requires_grad_()
        opt = torch.optim.Adam([a, b], lr=RATE)
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = -freq @ scores(a, b, xs)
            if conditional:
                loss = loss + scores(a, b, marks, obs).mean()
            loss.backward()
            opt.step()
        if not torch.isfinite(loss):
            raise ArithmeticError('Non-finite training loss')
        lp = a.detach().double().log_softmax(0).numpy()
        logits = b.detach().double().numpy()
        offset = lp - np.logaddexp(0., logits).sum(axis=1)
        # Enumerate only for evaluation. Fitting uses the observed states.
        laws.append(np.concatenate([np.exp(block @ logits.T + offset).sum(1)
                                   for block in np.array_split(trees.states(width), (1 << width)//1024)]))
    return np.column_stack(laws)


def evaluate(job):
    folder, domain, model, steps = job
    torch.set_num_threads(1)
    test_gradient()
    folder = folder / domain
    with gzip.open(counts.FILE, 'rt') as f:
        sample = json.load(f)[domain][model]
    edges, val, keep, _ = protocol(folder)
    width = len(read(folder / 'attrs_selected.json'))
    capacity = read(folder / 'capacity.json')['selected_C']
    table = trees.states(width)
    raw = counts.unpack(sample['fit'], width)
    assert raw.sum() == grid.budget(domain, model)*len(val)
    fits = optimize(raw, width, sorted(val), capacity, steps)
    tree = trees.fit(np.repeat(table, raw, axis=0), table)[0][:, 1]
    laws = np.column_stack((fits, .9 * fits[:, 1] + .1 * tree))
    np.testing.assert_allclose(laws.sum(0), 1, atol=1e-10, rtol=0)
    assert np.all(laws > 0)
    ids = np.flatnonzero(keep)
    assert sorted(map(int, sample['test'])) == ids.tolist()
    rows = np.array([counts.score(laws, table, edges[i], counts.unpack(sample['test'][str(i)], width))
                     for i in ids])
    results = {name: dict(zip(counts.METRICS, row.tolist()))
               for name, row in zip(('pooled', 'conditional', 'conditional_plus_tree'), rows.mean(axis=0))}
    print(domain, model, 'mean teacher TV', *(round(a['teacher'], 6) for a in results.values()), flush=True)
    return domain, model, dict(pairs=len(ids), steps=steps, seed=0, results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=grid.PROTOCOL)
    parser.add_argument('--domain', choices=DOMAINS)
    parser.add_argument('--model', choices=LLMS)
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps,args.workers)<1:
        parser.error('steps and workers must be positive')
    jobs = [(args.protocol, d, m, args.steps) for d in DOMAINS if args.domain in (None,d)
            for m in LLMS if args.model in (None,m)]
    summary = {}
    if args.workers == 1:
        results = map(evaluate, jobs)
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs),args.workers)) as pool:
            results = list(pool.map(evaluate,jobs))
    for domain, model, row in results:
        summary.setdefault(domain,{})[model] = row
    args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
