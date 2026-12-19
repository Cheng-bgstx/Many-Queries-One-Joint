"""Same-information baselines for projective distillation (plan level, TEST edges, C=256, seed 0).

Every arm below is one mixture joint, hence compatible by construction; they differ only in how the planner's samples
are used:
  uncond   : MLE on 7480 complete records the planner writes for an EMPTY request (no attribute named)
  pooled   : MLE on the same validation samples as ours, pooled across requests (the request is ignored, i.e. the
             projective term -log q(a_S) is dropped; every request keeps equal weight)
  ours     : projective distillation (sum log q(x) - log q(a_S)) on the same samples
at the matched budget m=10 per validation request (7480 samples) and, for the open LLMs, at the full pools.
Metrics: target ExLCI3 and fidelity (triple TV to q*) as in distill_extra.evaluate, plus teacher fit: triple TV between
the joint's conditional and the planner's own free answers on the 64 coarse test requests (how much of the
planner's per-request knowledge the joint retains).
-> results_v2/same_info_baselines.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, ev_of, proj_hist, triples  # noqa: E402
from distill_extra import EDGES, evaluate, pools  # noqa: E402
from joints import distill_mixture  # noqa: E402

K = len(ATTRS)
LLMS = ['qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b', 'gpt-5.4-mini', 'claude-haiku-4-5']
OPEN = LLMS[:3]


def teacher_fit(f, src, n=200):
    z = np.load(RS/f'llm_plans_{src}_test.npz'); tv = []
    for e in EDGES:
        ev = ev_of(e); key = json.dumps({str(k): ev[k] for k in sorted(ev)})
        t = z[key][:n].astype(np.int64); cols = triples(e, K)
        s = f(ev, 2000, np.random.default_rng([e['id'], 13]))
        tv.append((.5*np.abs(proj_hist(s, cols)-proj_hist(t, cols)).sum(1)).mean())
    return float(np.mean(tv))


def run(f, src):
    r = evaluate(f); r['teacher_tv3'] = teacher_fit(f, src); return r


def main():
    path = RS/'same_info_baselines.json'
    out = json.load(open(path)) if path.exists() else {}
    save = lambda: path.write_text(json.dumps(out, indent=1))
    for src in LLMS:
        u = RS/f'llm_plans_{src}_uncond.npz'
        P = pools(src)
        arms = {}
        if u.exists() and len(np.load(u)['{}']) >= 7480:
            arms['uncond|m10'] = lambda: [({}, np.load(u)['{}'][:7480].astype(np.int64))]
        arms['pooled|m10'] = lambda: [({}, s[:10]) for _, s in P]
        arms['ours|m10'] = lambda: [(ev, s[:10]) for ev, s in P]
        if src in OPEN:
            arms['pooled|full'] = lambda: [({}, s) for _, s in P]
            arms['ours|full'] = lambda: P
        for a, groups in arms.items():
            key = f'{src}|{a}'
            if key not in out:
                out[key] = run(distill_mixture(groups(), C=256)[0], src)
                print(key, {k: round(v, 4) for k, v in out[key].items()}, flush=True); save()


if __name__ == '__main__':
    main()
