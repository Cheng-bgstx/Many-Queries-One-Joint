"""Two checks that compatibility is not bought by collapse (plan level, 64 TEST pairs, 500 per stream).
  diversity : per coarse request, distinct complete states among the plans and mean binary entropy (bits) of the open
              attributes, for each planner arm in Table 1
  collapse  : an 'ignore-request' completer that always draws a record from the population marginal (request neither
              used nor overwritten): compatible and close to the population on average, but it ignores the request
-> results_v2/diversity_collapse.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, Empirical, ev_of, exlci3, labels, proj_hist, triples  # noqa: E402

EDGES = json.load(open(RS/'edges_test.json'))
K, N = len(ATTRS), 500
ARMS = ['qwen2.5-3b_expand', 'qwen2.5-3b_dist', 'llama3.1-8b_expand', 'llama3.1-8b_dist', 'qwen3-8b_expand', 'qwen3-8b_dist',
        'llama3.1-8b-pooled_dist', 'pcd_data', 'oracle']


def H(p):
    p = np.clip(p, 1e-9, 1-1e-9)
    return -(p*np.log2(p)+(1-p)*np.log2(1-p))


def main():
    out = {'diversity': {}}
    for a in ARMS:
        f = RS/f'plans_{a}.npz'
        if not f.exists():
            continue
        z = np.load(f); d, h = [], []
        for e in EDGES:
            x = z[f'e{e["id"]}_coarse'][:N]; U = [k for k in range(K) if str(k) not in e['coarse']]
            d.append(len({tuple(r) for r in x})); h.append(float(H(x[:, U].mean(0)).mean()))
        out['diversity'][a] = {'distinct_states': float(np.mean(d)), 'entropy_bits': float(np.mean(h))}
        print(a, out['diversity'][a], flush=True)
    tr = labels('train'); emp = Empirical(tr); ex, fid, lock = [], [], []
    for e in EDGES:
        rng = np.random.default_rng([e['id'], 5]); cols = triples(e, K); S = [int(k) for k in e['coarse']]
        c, m1, m2 = (emp({}, N, rng) for _ in range(3))
        ref = proj_hist(tr[np.all(tr[:, S] == list(e['coarse'].values()), 1)], cols)
        ex.append(exlci3(c, m1, m2, cols)); fid.append(float((.5*np.abs(proj_hist(c, cols)-ref).sum(1)).mean()))
        lock.append(float((c[:, S] == list(e['coarse'].values())).all(1).mean()))
    out['collapse'] = {'target_exlci3': float(np.mean(ex)), 'fidelity_tv3': float(np.mean(fid)), 'lock': float(np.mean(lock))}
    print('collapse', out['collapse'])
    (RS/'diversity_collapse.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
