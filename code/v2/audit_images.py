"""Image-level audit at K=16 from the decoded streams of render.py, paired by edge across arms.

Per edge: target ExLCI3 (coarse vs q*-weighted mixture streams, minus null between the two mixture streams, mean over
triples of unspecified attributes), realized fidelity TV3 (decoded coarse vs the decoded Oracle-PCD coarse stream is NOT used;
reference is q* on TRAIN labels, so oracle error is included for every arm alike), LockAcc (all requested attributes read
back), trace agreement (decoded vs declared unspecified attributes).
Usage: python audit_images.py [T2I]   -> results_v2/image_table_{t2i}.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, exlci3, labels, proj_hist, triples  # noqa: E402

EDGES = json.load(open(RS/'edges_test.json'))
K = len(ATTRS)


def per_edge(t2i, arm):
    d = RS/f'img_{t2i}_{arm}'
    plans = np.load(RS/f'plans_{arm}.npz') if arm != 'direct' else None
    tr, rows = labels('train'), {}
    for e in EDGES:
        f = d/f'edge{e["id"]:03d}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        c, m1, m2 = (z[f'dec_{s}'].astype(np.int64) for s in ('coarse', 'mix1', 'mix2'))
        cols, S = triples(e, K), [int(k) for k in e['coarse']]
        ref = proj_hist(tr[np.all(tr[:, S] == list(e['coarse'].values()), 1)], cols)
        U = [k for k in range(K) if k not in S]
        rec = {'exlci3': exlci3(c, m1, m2, cols),
               'fidelity_tv3': float((.5*np.abs(proj_hist(c, cols)-ref).sum(1)).mean()),
               'lock_acc': float((c[:, S] == list(e['coarse'].values())).all(1).mean())}
        if plans is not None:
            decl = plans[f'e{e["id"]}_coarse']
            rec['trace_attr'] = float((c[:, U] == decl[:, U]).mean())
        rows[e['id']] = rec
    return rows


def ci(x, rng):
    return [float(x.mean())] + np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)],
                                             [2.5, 97.5]).round(4).tolist()


def main(t2i='sdxl-turbo'):
    arms = sorted(p.name[len(f'img_{t2i}_'):] for p in RS.glob(f'img_{t2i}_*') if p.is_dir())
    data = {a: per_edge(t2i, a) for a in arms}
    data = {a: v for a, v in data.items() if v}
    if not data:
        raise ValueError(f"No decoded streams for {t2i}")
    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    if not common:
        raise ValueError("No shared edges across arms")
    print(f"Comparing {len(common)} shared edges of {len(EDGES)}")
    rng = np.random.default_rng(0)
    g = lambda a, k: np.array([data[a][e][k] for e in common])
    out = {'t2i': t2i, 'edges': len(common), 'rows': {}, 'paired': {}}
    for a in data:
        out['rows'][a] = {k: ci(g(a, k), rng) for k in data[a][common[0]]}
    if 'direct' in data and 'oracle' in data:
        D, O = g('direct', 'exlci3'), g('oracle', 'exlci3')
        for a in data:
            if a in ('direct', 'oracle'):
                continue
            A = g(a, 'exlci3')
            close = lambda i: 1-(A[i].mean()-O[i].mean())/(D[i].mean()-O[i].mean())
            boot = [close(rng.integers(0, len(A), len(A))) for _ in range(5000)]
            out['rows'][a]['gap_closure'] = [float(close(np.arange(len(A))))] + np.percentile(boot, [2.5, 97.5]).round(3).tolist()
    pairs = [('llama3.1-8b_dist', 'llama3.1-8b_expand'), ('qwen2.5-3b_dist', 'qwen2.5-3b_expand'),
             ('anyorder_dist', 'anyorder_pq'), ('pcd_data', 'llama3.1-8b_expand'), ('pcd_data', 'anyorder_pq'),
             ('pcd_data', 'direct'), ('llama3.1-8b_expand', 'direct'), ('pcd_data', 'oracle')]
    for a, b in pairs:
        if a in data and b in data:
            out['paired'][f'{a} - {b}'] = {k: ci(g(a, k)-g(b, k), rng) for k in ('exlci3', 'fidelity_tv3', 'lock_acc')}
    (RS/f'image_table_{t2i}.json').write_text(json.dumps(out, indent=1))
    for a, r in out['rows'].items():
        print(f'{a:22s}', {k: v[0] if isinstance(v, list) else v for k, v in r.items()})
    for k, v in out['paired'].items():
        print(k, {kk: vv for kk, vv in v.items()})


if __name__ == '__main__':
    main(*sys.argv[1:])
