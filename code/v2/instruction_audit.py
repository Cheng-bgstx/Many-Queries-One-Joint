"""Instruction sensitivity (plan level, TEST edges): population instruction vs deployed-style caption upsampling.

For each LLM and instruction: the free sampler (first 500 accepted samples per request) and the joint distilled from its
own validation samples (25 per request, C=256). All arms are audited at the same stream size n=250 so that the two
instructions are compared like for like (smaller than the main study's n=500, hence slightly noisier).
-> results_v2/instruction_audit.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, ev_of, labels, proj_hist, triples  # noqa: E402
from distill import val_requests  # noqa: E402
from joints import distill_mixture  # noqa: E402

EDGES = json.load(open(RS/'edges_test.json'))
K, n = len(ATTRS), 250
tv = lambda a, b: .5*np.abs(a-b).sum(1)


def streams(get, e, weight, rng):
    """coarse, mix1, mix2 of size n; get(ev, start, size) returns samples."""
    coarse = get(ev_of(e), 0, n)
    take, mix = [0, 0], []
    for _ in range(2):
        rv = rng.random(n) < weight
        x = np.empty((n, K), np.int64)
        for v in (0, 1):
            idx = np.flatnonzero(rv == v)
            x[idx] = get(ev_of(e, v), take[v], len(idx)); take[v] += len(idx)
        mix.append(x)
    return coarse, mix


def audit(get):
    tr, rows = labels('train'), []
    for e in EDGES:
        cols, r = triples(e, K), e['refinement_factor']
        S = [int(k) for k in e['coarse']]
        ref = proj_hist(tr[np.all(tr[:, S] == list(e['coarse'].values()), 1)], cols)
        c, (m1, m2) = streams(get, e, e['q_r1'], np.random.default_rng([e['id'], 5]))
        target = float((tv(proj_hist(c, cols), proj_hist(m1, cols)) - tv(proj_hist(m1, cols), proj_hist(m2, cols))).mean())
        w = get(ev_of(e), n, n)[:, r].mean()  # own refinement law from a held-out half
        c2, (i1, i2) = streams(get, e, w, np.random.default_rng([e['id'], 6]))
        internal = float((tv(proj_hist(c2, cols), proj_hist(i1, cols)) - tv(proj_hist(i1, cols), proj_hist(i2, cols))).mean())
        rows.append({'edge': e['id'], 'target': target, 'internal': internal,
                     'fidelity': float(tv(proj_hist(c, cols), ref).mean())})
    return rows


def main():
    path = RS/'instruction_audit.json'
    out = json.load(open(path)) if path.exists() else {}
    reqs = val_requests()
    for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b', 'qwen3-14b'):
        for instr in ('population', 'upsample'):
            tag = '' if instr == 'population' else '_upsample'
            if not (RS/f'llm_plans_{m}{tag}_validation.npz').exists() or f'{m}|{instr}|dist' in out:
                continue
            z = {k: v.astype(np.int64) for k, v in np.load(RS/f'llm_plans_{m}{tag}_test.npz').items()}
            key = lambda ev: json.dumps({str(i): ev[i] for i in sorted(ev)})
            pool = lambda ev, s, k: z[key(ev)][s:s+k]
            vz = np.load(RS/f'llm_plans_{m}{tag}_validation.npz')
            mj, _ = distill_mixture([(ev, vz[kk][:25].astype(np.int64)) for kk, ev in reqs.items()], C=256)
            rng = np.random.default_rng(0)
            dist = lambda ev, s, k: mj(ev, k, rng)
            for arm, get in (('expand', pool), ('dist', dist)):
                rows = audit(get)
                out[f'{m}|{instr}|{arm}'] = {k: float(np.mean([r[k] for r in rows])) for k in ('internal', 'target', 'fidelity')} | {'rows': rows}
                print(m, instr, arm, {k: round(v, 4) for k, v in out[f'{m}|{instr}|{arm}'].items() if k != 'rows'}, flush=True)
            st = json.load(open(RS/f'llm_plans_{m}{tag}_test_stats.json'))
            out[f'{m}|{instr}|reject'] = st['rejected']/st['calls']
            path.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
