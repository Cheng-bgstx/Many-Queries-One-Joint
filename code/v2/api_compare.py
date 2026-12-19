"""C9: proprietary planners (API) against the open LLMs at a matched stream size.

API pools hold 200 free samples per test request (10 per validation request for distillation), so every arm here is
audited at n=100 per stream (internal audit: 200 per request), the open LLMs and references included, from the first
samples of their pools / plans. Images: SDXL-Turbo renders at V2_N=100 for the API arms; references use the first 100
images of each stream of the main renders (same seeds; r draws of the second mixture stream are fresh but equally
distributed). -> results_v2/api_compare.json
"""
import json
import sys
import zlib
import numpy as np

from core import RS, ev_of, exlci3, labels, proj_hist, triples  # noqa: E402
from plans import EDGES, K, Pool, planner  # noqa: E402
import audit_images as A  # noqa: E402

N = 100
API = ['gpt-5.4-mini', 'claude-haiku-4-5']
OPEN = ['qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b']
B = 5000


def boot(x, rng):
    return [float(x.mean())] + np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)], [2.5, 97.5]).tolist()


def plan_rows(arm):
    f, tr, rows = planner(arm), labels('train'), []
    for e in EDGES:
        if isinstance(f, Pool):
            f.used = {k: 0 for k in f.used}
        cols, w = triples(e, K), e['q_r1']
        shared = np.random.default_rng([e['id'], 99])
        rv = [shared.random(N) < w for _ in range(2)]
        rng = np.random.default_rng([e['id'], zlib.crc32(arm.encode()) % 997])
        coarse, mix = f(ev_of(e), N, rng), []
        for s in range(2):
            x = np.empty((N, K), np.int64)
            for v in (0, 1):
                idx = np.flatnonzero(rv[s] == v)
                if len(idx):
                    x[idx] = f(ev_of(e, v), len(idx), rng)
            mix.append(x)
        ref = proj_hist(tr[np.all(tr[:, list(map(int, e['coarse']))] == list(e['coarse'].values()), 1)], cols)
        rows.append({'target': exlci3(coarse, mix[0], mix[1], cols),
                     'fid': float((.5*np.abs(proj_hist(coarse, cols)-ref).sum(1)).mean())})
    return {k: np.array([r[k] for r in rows]) for k in ('target', 'fid')}


def internal_rows(arm, n=2*N):
    import internal_audit as I
    f, out = planner(arm), []
    for e in EDGES:
        rng, r, cols = np.random.default_rng([e['id'], 31]), e['refinement_factor'], triples(e, K)
        c = I.draws(arm, f, ev_of(e), n, rng)
        R = [I.draws(arm, f, ev_of(e, v), n, rng) for v in (0, 1)]
        h = n//2; w = c[h:, r].mean(); take, mixes = [0, 0], []
        for _ in range(2):
            rv = rng.random(h) < w
            x = np.empty((h, K), np.int64)
            for v in (0, 1):
                idx = np.flatnonzero(rv == v)
                x[idx] = R[v][take[v]:take[v]+len(idx)]; take[v] += len(idx)
            mixes.append(x)
        tv = lambda x, y: .5*np.abs(proj_hist(x, cols)-proj_hist(y, cols)).sum(1)
        out.append(tv(c[:h], mixes[0]).mean()-tv(mixes[0], mixes[1]).mean())
    return np.array(out)


def diversity(m):
    """Distinct complete states per request in the test pool, and mean per-attribute entropy (bits) of unrequested ones."""
    z = np.load(RS/f'llm_plans_{m}_test.npz'); d, H = [], []
    # Exclude stale pilot requests retained in resumed pools.
    keys = {}
    for edge in EDGES:
        for v in (None, 0, 1):
            ev = ev_of(edge, v)
            keys[json.dumps({str(i): ev[i] for i in sorted(ev)})] = None
    for k in keys:
        x = z[k][:200]; ev = json.loads(k); U = [i for i in range(K) if str(i) not in ev]
        d.append(len({tuple(r) for r in x})); p = x[:, U].mean(0).clip(1e-9, 1-1e-9)
        H.append(float((-(p*np.log2(p)+(1-p)*np.log2(1-p))).mean()))
    return {'distinct_states': float(np.mean(d)), 'entropy_bits': float(np.mean(H))}


def image_rows(arm):
    d, tr, rows = RS/f'img_sdxl-turbo_{arm}', labels('train'), {}
    for e in EDGES:
        f = d/f'edge{e["id"]:03d}.npz'
        if not f.exists():
            return None
        z = np.load(f)
        c, m1, m2 = (z[f'dec_{s}'][:N].astype(np.int64) for s in ('coarse', 'mix1', 'mix2'))
        cols, S = triples(e, K), [int(k) for k in e['coarse']]
        ref = proj_hist(tr[np.all(tr[:, S] == list(e['coarse'].values()), 1)], cols)
        rows[e['id']] = (exlci3(c, m1, m2, cols), float((.5*np.abs(proj_hist(c, cols)-ref).sum(1)).mean()),
                         float((c[:, S] == list(e['coarse'].values())).all(1).mean()))
    return {k: np.array([rows[e['id']][i] for e in EDGES]) for i, k in enumerate(('exlci3', 'fid', 'lock'))}


def main():
    rng = np.random.default_rng(0)
    out = {'n_per_stream': N, 'internal_n': 2*N, 'plans': {}, 'images': {}, 'paired': {}, 'diversity': {}}
    arms = ['oracle', 'pcd_data'] + [f'{m}_{t}' for m in OPEN+API for t in ('expand', 'dist')]
    P = {}
    for a in arms:
        P[a] = plan_rows(a)
        r = {'target': boot(P[a]['target'], rng), 'fid': float(P[a]['fid'].mean())}
        if a.endswith(('_expand', '_dist')):
            r['internal'] = boot(internal_rows(a), rng)
        out['plans'][a] = r; print('plan', a, {k: (round(v[0], 4) if isinstance(v, list) else round(v, 4)) for k, v in r.items()},
                                   flush=True)
    for m in OPEN+API:
        out['diversity'][m] = diversity(m)
        out['paired'][m] = {'plan_target': boot(P[f'{m}_dist']['target']-P[f'{m}_expand']['target'], rng),
                            'plan_fid': boot(P[f'{m}_dist']['fid']-P[f'{m}_expand']['fid'], rng)}
    I = {a: image_rows(a) for a in ['direct', 'oracle', 'pcd_data'] + [f'{m}_{t}' for m in OPEN+API for t in ('expand', 'dist')]}
    I = {a: v for a, v in I.items() if v is not None}
    D, O = I['direct']['exlci3'], I['oracle']['exlci3']
    for a, v in I.items():
        X = v['exlci3']
        close = lambda i: 1-(X[i].mean()-O[i].mean())/(D[i].mean()-O[i].mean())
        out['images'][a] = {'exlci3': boot(X, rng), 'fid': float(v['fid'].mean()), 'lock': float(v['lock'].mean()),
                            'closure': [float(close(np.arange(len(X))))] + np.percentile(
                                [close(rng.integers(0, len(X), len(X))) for _ in range(B)], [2.5, 97.5]).tolist()}
        print('image', a, round(out['images'][a]['exlci3'][0], 4), 'closure', round(out['images'][a]['closure'][0], 3), flush=True)
    for m in OPEN+API:
        if f'{m}_dist' in I and f'{m}_expand' in I:
            out['paired'][m].update({f'img_{k}': boot(I[f'{m}_dist'][k]-I[f'{m}_expand'][k], rng) for k in ('exlci3', 'fid', 'lock')})
    for m in API:
        out['stats_'+m] = json.load(open(RS/f'llm_plans_{m}_test_stats.json'))
    (RS/'api_compare.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['paired'], indent=0)[:3000])
    print(out['diversity'])


if __name__ == '__main__':
    main()
