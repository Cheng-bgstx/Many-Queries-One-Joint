"""C7/C8 summaries on the 32-edge CelebA subset (first 100 images per stream):
  vlm  : the same SDXL-Turbo images read by Qwen2.5-VL-7B instead of the CLIP probe (img_vlm_{arm}: dec_ = VLM, clip_ = CLIP)
  flux : FLUX.1-schnell renders read by the CLIP probe (img_flux1-schnell_{arm}), SDXL-Turbo on the same edges for reference
Target ExLCI3, closure vs Direct/Oracle-PCD (bootstrap over edges), fidelity, LockAcc, paired distilled-minus-expansion.
-> results_v2/second_reader_renderer.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, exlci3, labels, proj_hist, triples  # noqa: E402

EDGES = json.load(open(RS/'edges_test.json'))[:32]
K, N = len(ATTRS), 100
ARMS = ['direct', 'oracle', 'pcd_data', 'llama3.1-8b_expand', 'llama3.1-8b_dist']


def rows(load):
    tr, out = labels('train'), {'exlci3': [], 'fid': [], 'lock': []}
    for e in EDGES:
        z = load(e)
        if z is None:
            return None
        c, m1, m2 = (x[(x >= 0).all(1)].astype(np.int64) for x in z)  # drop unreadable VLM answers (none so far)
        cols, S = triples(e, K), [int(k) for k in e['coarse']]
        ref = proj_hist(tr[np.all(tr[:, S] == list(e['coarse'].values()), 1)], cols)
        out['exlci3'].append(exlci3(c, m1, m2, cols))
        out['fid'].append(float((.5*np.abs(proj_hist(c, cols)-ref).sum(1)).mean()))
        out['lock'].append(float((c[:, S] == list(e['coarse'].values())).all(1).mean()))
    return {k: np.array(v) for k, v in out.items()}


def loader(d, key='dec'):
    def f(e):
        p = RS/d/f'edge{e["id"]:03d}.npz'
        if not p.exists():
            return None
        z = np.load(p)
        return [z[f'{key}_{s}'][:N] for s in ('coarse', 'mix1', 'mix2')]
    return f


def summarize(data, rng):
    D, O, out = data['direct']['exlci3'], data['oracle']['exlci3'], {'arms': {}, 'paired': {}}
    boot = lambda x: [float(x.mean())] + np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)],
                                                       [2.5, 97.5]).tolist()
    for a, v in data.items():
        X = v['exlci3']
        close = lambda i: 1-(X[i].mean()-O[i].mean())/(D[i].mean()-O[i].mean())
        out['arms'][a] = {'exlci3': boot(X), 'fid': float(v['fid'].mean()), 'lock': float(v['lock'].mean()),
                          'closure': [float(close(np.arange(len(X))))] + np.percentile(
                              [close(rng.integers(0, len(X), len(X))) for _ in range(5000)], [2.5, 97.5]).tolist()}
    if 'llama3.1-8b_dist' in data and 'llama3.1-8b_expand' in data:
        out['paired'] = {k: boot(data['llama3.1-8b_dist'][k]-data['llama3.1-8b_expand'][k]) for k in ('exlci3', 'fid', 'lock')}
    return out


def main():
    rng, res = np.random.default_rng(0), {'edges': len(EDGES), 'n_per_stream': N}
    for name, mk in (('vlm', lambda a: loader(f'img_vlm_{a}')), ('vlm_clip', lambda a: loader(f'img_vlm_{a}', 'clip')),
                     ('flux', lambda a: loader(f'img_flux1-schnell_{a}')), ('sdxl', lambda a: loader(f'img_sdxl-turbo_{a}'))):
        data = {a: rows(mk(a)) for a in ARMS}
        data = {a: v for a, v in data.items() if v is not None}
        if 'direct' in data and 'oracle' in data:
            res[name] = summarize(data, rng)
            print(name, {a: (round(r['exlci3'][0], 4), round(r['closure'][0], 2)) for a, r in res[name]['arms'].items()},
                  {k: [round(x, 4) for x in v] for k, v in res[name]['paired'].items()}, flush=True)
    agree, n = np.zeros(K), 0  # per-attribute agreement of the two readers on the same images
    for a in ARMS:
        for e in EDGES:
            p = RS/f'img_vlm_{a}'/f'edge{e["id"]:03d}.npz'
            if p.exists():
                z = np.load(p)
                for s in ('coarse', 'mix1', 'mix2'):
                    d, c = z[f'dec_{s}'], z[f'clip_{s}']; ok = (d >= 0).all(1)
                    agree += (d[ok] == c[ok]).sum(0); n += ok.sum()
    if n:
        res['reader_agreement'] = dict(zip(ATTRS, (agree/n).round(3).tolist())); res['reader_images'] = int(n)
        stats = RS/'vlm_read_stats.json'
        if stats.exists():
            res['vlm_read_stats'] = json.load(open(stats))
    (RS/'second_reader_renderer.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
