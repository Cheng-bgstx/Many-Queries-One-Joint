"""Zero-sampling-cost ablations of sample-based projective distillation (plan level, TEST edges, reuse validation pools).

  budget   : Qwen3-8B samples per request m in {10, 25, 50} x C in {64, 256}       (complements distill_ablation.json)
  seeds    : 5 random initializations of the (non-convex) fit, every LLM, full pools, C=256
  requests : number of validation requests |S| in {64, 128, 256, 512, all}, m=25, C=256 (random subsets, seed 0)
  c2f      : coarse-to-fine: fit only on validation requests with <=2 requested attributes, evaluate on test pairs whose
             coarse request has >=3 (compared with the planner's own expansion on the same pairs)
-> results_v2/distill_extra.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, ev_of, exlci3, labels, proj_hist, triples  # noqa: E402
from distill import val_requests  # noqa: E402
from joints import distill_mixture  # noqa: E402

EDGES = json.load(open(RS/'edges_test.json'))
K, N = len(ATTRS), 2000
LLMS = ['qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b']


def evaluate(f, edges=EDGES, N=N):
    tr, fid, ex = labels('train'), [], []
    for e in edges:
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


def pools(src):
    z = np.load(RS/f'llm_plans_{src}_validation.npz')
    return [(ev, z[k].astype(np.int64)) for k, ev in val_requests().items()]


def main(parts):
    path = RS/'distill_extra.json'
    out = json.load(open(path)) if path.exists() else {}
    save = lambda: path.write_text(json.dumps(out, indent=1))
    if 'budget' in parts:
        P = pools('qwen3-8b')
        for C in (64, 256):
            for m in (10, 25, 50):
                key = f'budget|qwen3-8b|C{C}|m{m}'
                if key not in out:
                    out[key] = evaluate(distill_mixture([(ev, s[:m]) for ev, s in P], C=C)[0]); print(key, out[key], flush=True); save()
    if 'seeds' in parts:
        for src in LLMS:
            P = pools(src)
            for seed in range(5):
                key = f'seeds|{src}|{seed}'
                if key not in out:
                    out[key] = evaluate(distill_mixture(P, C=256, seed=seed)[0]); print(key, out[key], flush=True); save()
    if 'requests' in parts:
        for src in LLMS:
            P = pools(src)
            for n in (64, 128, 256, 512, len(P)):
                key = f'requests|{src}|{n}'
                if key not in out:
                    idx = np.random.default_rng(0).permutation(len(P))[:n]
                    out[key] = evaluate(distill_mixture([(P[i][0], P[i][1][:25]) for i in idx], C=256)[0])
                    print(key, out[key], flush=True); save()
    if 'c2f' in parts:
        long_edges = [e for e in EDGES if len(e['coarse']) >= 3]
        out['c2f|n_test_pairs'] = len(long_edges)
        for src in LLMS:
            P = pools(src)
            short = [(ev, s) for ev, s in P if len(ev) <= 2]
            key = f'c2f|{src}'
            if key not in out:
                res = evaluate(distill_mixture(short, C=256)[0], long_edges, N=500)  # same stream size as the expansion audit
                full = evaluate(distill_mixture(P, C=256)[0], long_edges, N=500)
                pa = {r['edge']: r for r in json.load(open(RS/f'plan_audit_{src}_expand.json'))['rows']}
                exp = {'fidelity_tv3': float(np.mean([pa[e['id']]['fidelity_tv3'] for e in long_edges])),
                       'target_exlci3': float(np.mean([pa[e['id']]['target_exlci3'] for e in long_edges]))}
                out[key] = {'short_only': res, 'all_requests': full, 'expansion': exp, 'n_short_requests': len(short)}
                print(key, out[key], flush=True); save()


if __name__ == '__main__':
    main(sys.argv[1:] or ['budget', 'seeds', 'requests', 'c2f'])
