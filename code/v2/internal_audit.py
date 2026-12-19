"""Plan-level INTERNAL compatibility at K=16 (projected to triples of unspecified attributes):
  internal LCI3 = mean_triples TV( P_S , w_self P_{S,r=1} + (1-w_self) P_{S,r=0} ),  w_self = P_S(r=1)
estimated from two halves of each planner's samples (half A: estimate, half B: null and w_self), ExLCI-style.
One-joint planners are 0 by construction; the estimate shows the floor. Uses 1000 samples per request for every arm
(LLM arms: their free-sampled test pools).  -> results_v2/internal_audit.json
Usage: python internal_audit.py ARM [ARM ...]
"""
import json
import sys
import numpy as np

from core import RS, ev_of, proj_hist, triples  # noqa: E402
from plans import EDGES, K, N, planner  # noqa: E402


def draws(arm, f, ev, n, rng):
    if arm.endswith('_expand'):
        x = f.z[json.dumps({str(i): ev[i] for i in sorted(ev)})]
        if len(x) < n:
            raise ValueError(f"Need {n} samples per request for {arm}. Check pool sizes and V2_N.")
        return x[:n].astype(np.int64)
    return f(ev, n, rng)


def main(arms, n=2*N):
    path = RS/'internal_audit.json'
    out = json.load(open(path)) if path.exists() else {}
    for arm in arms:
        f, rows = planner(arm), []
        for e in EDGES:
            rng, r, cols = np.random.default_rng([e['id'], 31]), e['refinement_factor'], triples(e, K)
            c = draws(arm, f, ev_of(e), n, rng)
            R = [draws(arm, f, ev_of(e, v), n, rng) for v in (0, 1)]
            h = n//2
            w = c[h:, r].mean()  # own refinement law, from the half not used as the coarse stream
            # two plain mixture streams of size h (r ~ w_self, then a fresh refined plan): same noise as the coarse stream
            take, mixes = [0, 0], []
            for _ in range(2):
                rv = rng.random(h) < w
                x = np.empty((h, K), np.int64)
                for v in (0, 1):
                    idx = np.flatnonzero(rv == v)
                    x[idx] = R[v][take[v]:take[v]+len(idx)]; take[v] += len(idx)
                mixes.append(x)
            tv = lambda x, y: .5*np.abs(proj_hist(x, cols)-proj_hist(y, cols)).sum(1)
            raw = tv(c[:h], mixes[0]).mean()
            null = tv(mixes[0], mixes[1]).mean()
            rows.append({'edge': e['id'], 'internal_exlci3': float(raw-null), 'raw': float(raw), 'null': float(null),
                         'w_self': float(w), 'q_r1': e['q_r1']})
        d = np.array([x['internal_exlci3'] for x in rows]); brng = np.random.default_rng(0)
        out[arm] = {'internal_exlci3': [float(d.mean())] + np.percentile(
            [d[brng.integers(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5]).round(4).tolist(),
            'mean_abs_refinement_law_gap': float(np.mean([abs(x['w_self']-x['q_r1']) for x in rows])), 'rows': rows}
        print(arm, out[arm]['internal_exlci3'], flush=True)
        path.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
