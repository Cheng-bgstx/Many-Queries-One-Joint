"""Aggregate the Free-Text Prompt Upsampling study (CelebA, 64 test pairs, n=250 per stream).

Compares:
  - raw    : unconstrained natural-language captions (Llama-3.1-8B) rendered directly by SDXL-Turbo
  - expand : the same free-text captions parsed into 16 attributes by Qwen2.5-3B (plans + template render)
  - dist   : projective distillation fitted to Qwen2.5-3B-parsed validation captions (plans + template render)
Reference arms (direct, oracle) are truncated to the first 250 samples per stream for matched-n closure.
-> results_v2/freetext_summary.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, exlci3, labels, proj_hist, triples  # noqa: E402

EDGES = json.load(open(RS / 'edges_test.json'))
K = len(ATTRS)
N = 250


def ci(x, rng):
    x = np.asarray(x, dtype=np.float64)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def img_per_edge(arm, n=N):
    d = RS / f'img_sdxl-turbo_{arm}'
    tr = labels('train')
    rows = {}
    for e in EDGES:
        f = d / f'edge{e["id"]:03d}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        c, m1, m2 = (z[f'dec_{s}'][:n].astype(np.int64) for s in ('coarse', 'mix1', 'mix2'))
        cols, S = triples(e, K), [int(k) for k in e['coarse']]
        ref = proj_hist(tr[np.all(tr[:, S] == list(e['coarse'].values()), 1)], cols)
        rows[e['id']] = {
            'exlci3': exlci3(c, m1, m2, cols),
            'fidelity_tv3': float((0.5 * np.abs(proj_hist(c, cols) - ref).sum(1)).mean()),
            'lock_acc': float((c[:, S] == list(e['coarse'].values())).all(1).mean()),
        }
    return rows


def main():
    rng = np.random.default_rng(0)
    m = 'llama3.1-8b_freetext'
    st_val = json.load(open(RS / f'llm_plans_{m}_validation_stats.json'))
    st_te = json.load(open(RS / f'llm_plans_{m}_test_stats.json'))
    rej_rate = (st_val['rejected'] + st_te['rejected']) / max(st_val['calls'] + st_te['calls'], 1)

    ia = json.load(open(RS / 'internal_audit.json'))
    out = {
        'model': 'llama3.1-8b',
        'parser': st_te.get('parser', 'qwen2.5-3b'),
        'n_per_stream': N,
        'parse_calls': int(st_val['calls'] + st_te['calls']),
        'parse_rejected': int(st_val['rejected'] + st_te['rejected']),
        'parse_reject_rate': float(rej_rate),
        'plans': {},
        'images': {},
        'paired': {},
    }

    plan_per = {}
    for tag, arm in (('expand', f'{m}_expand'), ('dist', f'{m}_dist')):
        pa = {r['edge']: r for r in json.load(open(RS / f'plan_audit_{arm}.json'))['rows']}
        in_r = {r['edge']: r for r in ia[arm]['rows']}
        E = sorted(pa)
        plan_per[tag] = {
            'internal': np.array([in_r[e]['internal_exlci3'] for e in E]),
            'target': np.array([pa[e]['target_exlci3'] for e in E]),
            'fid': np.array([pa[e]['fidelity_tv3'] for e in E]),
        }
        out['plans'][tag] = {k: ci(v, rng) for k, v in plan_per[tag].items()}
        print('PLAN', tag, {k: round(v[0], 4) for k, v in out['plans'][tag].items()})

    out['paired']['plan_dist_minus_expand'] = {
        k: ci(plan_per['dist'][k] - plan_per['expand'][k], rng)
        for k in ('internal', 'target', 'fid')
    }

    D = img_per_edge('direct', N)
    O = img_per_edge('oracle', N)
    img_data = {'direct': D, 'oracle': O}
    for tag, arm in (('raw', f'{m}_raw'), ('expand', f'{m}_expand'), ('dist', f'{m}_dist')):
        rows = img_per_edge(arm, N)
        if len(rows) == 64:
            img_data[tag] = rows
    E = sorted(set.intersection(*[set(v) for v in img_data.values()]))
    Dv = np.array([D[e]['exlci3'] for e in E])
    Ov = np.array([O[e]['exlci3'] for e in E])

    for tag in ('direct', 'oracle', 'raw', 'expand', 'dist'):
        if tag not in img_data:
            continue
        rows = img_data[tag]
        rec = {k: ci([rows[e][k] for e in E], rng) for k in ('exlci3', 'fidelity_tv3', 'lock_acc')}
        A = np.array([rows[e]['exlci3'] for e in E])
        close = lambda idx: 1.0 - (A[idx].mean() - Ov[idx].mean()) / (Dv[idx].mean() - Ov[idx].mean())
        boot = [close(rng.integers(0, len(A), len(A))) for _ in range(5000)]
        rec['closure'] = [float(close(np.arange(len(A)))), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        out['images'][tag] = rec
        print('IMG ', tag, f"exlci={rec['exlci3'][0]:.4f} close={100*rec['closure'][0]:.1f}% "
              f"fid={rec['fidelity_tv3'][0]:.3f} lock={rec['lock_acc'][0]:.3f}")

    for a, b, name in (('dist', 'raw', 'dist_minus_raw'), ('dist', 'expand', 'dist_minus_expand'), ('expand', 'raw', 'expand_minus_raw')):
        if a in img_data and b in img_data:
            out['paired'][name] = {
                k: ci([img_data[a][e][k] - img_data[b][e][k] for e in E], rng)
                for k in ('exlci3', 'fidelity_tv3', 'lock_acc')
            }
            print('PAIR', name, out['paired'][name]['exlci3'])

    (RS / 'freetext_summary.json').write_text(json.dumps(out, indent=1))
    print('Saved results_v2/freetext_summary.json')


if __name__ == '__main__':
    main()
