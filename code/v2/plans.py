"""Stage A: complete-state plans of every planner on the TEST edges, and the plan-level projected audit.

Per edge: coarse stream (n plans for a_S) and two independent mixture streams (r ~ q*(r|a_S), then plans for a_S+r). The r
draws are shared by all planners (paired comparison). LLM planners use disjoint draws within each edge. In V2_N mode shared requests can reuse samples across edges.
Internal (self-weighted) audit uses each planner's own P_S(r) estimated from its coarse plans.

Usage: python plans.py ARM [ARM ...]  -> results_v2/plans_{arm}.npz, results_v2/plan_audit_{arm}.json
ARMs: oracle, pcd_data, anyorder_pq, anyorder_dist, {llm}_expand, {llm}_dist   (llm = llama3.1-8b | qwen2.5-3b)
"""
import json
import os
import zlib
import sys
import numpy as np
import torch

from core import ATTRS, RS, RUNS, Empirical, MixtureJoint, ev_of, exlci3, labels, proj_hist, triples
from joints import AnyOrderNet, AnyOrderSampler

N = int(os.environ.get('V2_N', 500))  # stream size; natural-image domains use 250
EDGES = json.load(open(RS/'edges_test.json'))
K = len(ATTRS)


class Pool:
    """Free-sampled plans of a deployed planner, consumed without reuse (fresh plans for every stream)."""

    def __init__(self, path):
        self.z = {k: v.astype(np.int64) for k, v in np.load(path).items()}
        self.used = {k: 0 for k in self.z}

    def __call__(self, ev, n, rng):
        k = json.dumps({str(i): ev[i] for i in sorted(ev)})
        s = self.used[k]
        if s+n > len(self.z[k]):
            raise RuntimeError(f'pool exhausted for {k}: need {s+n}, have {len(self.z[k])}')
        self.used[k] = s+n
        return self.z[k][s:s+n]


def planner(arm):
    if arm == 'oracle':
        return Empirical(labels('train'))
    if arm == 'pcd_data':
        return MixtureJoint.load(RUNS/'mixture_data.npz')
    if arm == 'anyorder_pq':
        m = AnyOrderNet(K); m.load_state_dict(torch.load(RUNS/'anyorder_w512.pt')); return AnyOrderSampler(m.cuda().eval())
    if arm.endswith('_dist'):
        return MixtureJoint.load(RUNS/f'mixture_{arm[:-5]}_distilled.npz')
    if arm.endswith('_expand'):
        return Pool(RS/f'llm_plans_{arm[:-7]}_test.npz')
    raise ValueError(arm)


def target_proj(e, q, cols):
    return proj_hist(q(ev_of(e), 20000, np.random.default_rng(e['id'])), cols)  # Oracle-PCD reference law (finite, exact data)


def main(arm):
    f, tr = planner(arm), labels('train')
    save, rows = {}, []
    for e in EDGES:
        if isinstance(f, Pool) and 'V2_N' in os.environ:  # natural-image domains: 500-sample pools, reused afresh per edge
            f.used = {k: 0 for k in f.used}
        cols = triples(e, K)
        w = e['q_r1']
        shared = np.random.default_rng([e['id'], 99])  # r draws shared by all planners
        rv = [shared.random(N) < w for _ in range(2)]
        rng = np.random.default_rng([e['id'], zlib.crc32(arm.encode()) % 997])
        coarse = f(ev_of(e), N, rng)
        mix = []
        for s in range(2):
            x = np.empty((N, K), np.int64)
            for v in (0, 1):
                idx = np.flatnonzero(rv[s] == v)
                if len(idx):
                    x[idx] = f(ev_of(e, v), len(idx), rng)
            mix.append(x)
        save[f'e{e["id"]}_coarse'], save[f'e{e["id"]}_mix1'], save[f'e{e["id"]}_mix2'] = coarse, mix[0], mix[1]
        save[f'e{e["id"]}_rv1'], save[f'e{e["id"]}_rv2'] = rv[0], rv[1]
        tv = lambda a, b: .5*np.abs(a-b).sum(1)
        ref = proj_hist(tr[np.all(tr[:, list(map(int, e['coarse']))] == list(e['coarse'].values()), 1)], cols)
        rows.append({'edge': e['id'], 'target_exlci3': exlci3(coarse, mix[0], mix[1], cols),
                     'fidelity_tv3': float((tv(proj_hist(coarse, cols), ref)).mean()),
                     'r_marginal': float(coarse[:, e['refinement_factor']].mean()), 'q_r1': w})
    np.savez_compressed(RS/f'plans_{arm}.npz', **save)
    out = {'arm': arm, 'n': N, 'edges': len(rows), 'rows': rows}
    for k in ('target_exlci3', 'fidelity_tv3'):
        out[k] = float(np.mean([r[k] for r in rows]))
    (RS/f'plan_audit_{arm}.json').write_text(json.dumps(out, indent=1))
    print(arm, {k: round(out[k], 4) for k in ('target_exlci3', 'fidelity_tv3')}, flush=True)


if __name__ == '__main__':
    for a in sys.argv[1:]:
        main(a)
