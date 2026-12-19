"""Ablation of sample-based projective distillation (plan level, TEST edges, no images):
samples per validation request m in {10, 25, 50, 150} and mixture components C in {64, 256}, for each LLM source.
Metric: fidelity TV3 of the distilled joint on test requests (mean over triples) and target ExLCI3 (n=2000 per stream),
next to the LLM's own free sampler. -> results_v2/distill_ablation.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, ev_of, exlci3, labels, proj_hist, triples  # noqa: E402
from distill import val_requests  # noqa: E402
from joints import distill_mixture  # noqa: E402

EDGES = json.load(open(RS/'edges_test.json'))
K, N = len(ATTRS), 2000


def evaluate(f):
    tr, fid, ex = labels('train'), [], []
    for e in EDGES:
        rng, cols = np.random.default_rng([e['id'], 77]), triples(e, K)
        S = [int(k) for k in e['coarse']]
        ref = proj_hist(tr[np.all(tr[:, S] == list(e['coarse'].values()), 1)], cols)
        c = f(ev_of(e), N, rng)
        mix = []
        for _ in range(2):
            rv = rng.random(N) < e['q_r1']
            x = np.empty((N, K), np.int64)
            for v in (0, 1):
                idx = np.flatnonzero(rv == v)
                if len(idx):
                    x[idx] = f(ev_of(e, v), len(idx), rng)
            mix.append(x)
        fid.append((.5*np.abs(proj_hist(c, cols)-ref).sum(1)).mean()); ex.append(exlci3(c, mix[0], mix[1], cols))
    return {'fidelity_tv3': float(np.mean(fid)), 'target_exlci3': float(np.mean(ex))}


def main(sources):
    path = RS/'distill_ablation.json'
    out = json.load(open(path)) if path.exists() else {}
    reqs = val_requests()
    for src in sources:
        z = np.load(RS/f'llm_plans_{src}_validation.npz')
        for C in (64, 256):
            for m in (10, 25, 50, 150):
                key = f'{src}|C{C}|m{m}'
                if key in out:
                    continue
                samples = [(ev, z[k][:m].astype(np.int64)) for k, ev in reqs.items()]
                mj, _ = distill_mixture(samples, C=C)
                out[key] = evaluate(mj) | {'C': C, 'm': m, 'source': src}
                print(key, out[key], flush=True)
                path.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
