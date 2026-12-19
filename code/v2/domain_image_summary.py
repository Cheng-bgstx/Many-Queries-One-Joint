"""Image-level summary of one domain (run with V2_DOMAIN set): target ExLCI3 with closure vs Direct/Oracle-PCD, fidelity,
LockAcc, and paired distilled-minus-expansion differences per LLM. -> results_v2_{d}/image_summary.json
"""
import json
import sys
import numpy as np

import audit_images as A  # noqa: E402
from core import RS  # noqa: E402

ARMS = ['direct', 'oracle', 'pcd_data', 'qwen2.5-3b_expand', 'qwen2.5-3b_dist', 'llama3.1-8b_expand', 'llama3.1-8b_dist',
        'qwen3-8b_expand', 'qwen3-8b_dist', 'llama3.1-8b_upsample_expand', 'llama3.1-8b_upsample_dist']


def main():
    rng = np.random.default_rng(0)
    data = {a: A.per_edge('sdxl-turbo', a) for a in ARMS if (RS/f'img_sdxl-turbo_{a}').exists()}
    data = {a: v for a, v in data.items() if len(v) == 64}  # only fully rendered arms
    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    g = lambda a, k: np.array([data[a][e][k] for e in common])
    ci = lambda x: [float(x.mean())] + np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)],
                                                     [2.5, 97.5]).tolist()
    D, O = g('direct', 'exlci3'), g('oracle', 'exlci3')
    out = {'edges': len(common), 'arms': {}, 'paired': {}}
    for a in data:
        X = g(a, 'exlci3')
        close = lambda i: 1-(X[i].mean()-O[i].mean())/(D[i].mean()-O[i].mean())
        boot = [close(rng.integers(0, len(X), len(X))) for _ in range(5000)]
        out['arms'][a] = {'exlci3': ci(X), 'fidelity_tv3': float(g(a, 'fidelity_tv3').mean()),
                          'lock_acc': float(g(a, 'lock_acc').mean()),
                          'closure': [float(close(np.arange(len(X))))] + np.percentile(boot, [2.5, 97.5]).tolist()}
    for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b', 'llama3.1-8b_upsample'):
        if f'{m}_dist' in data and f'{m}_expand' in data:
            out['paired'][m] = {k: ci(g(f'{m}_dist', k)-g(f'{m}_expand', k)) for k in ('exlci3', 'fidelity_tv3', 'lock_acc')}
    (RS/'image_summary.json').write_text(json.dumps(out, indent=1))
    for a, r in out['arms'].items():
        print(f'{a:22s} ex {r["exlci3"][0]:.4f} closure {100*r["closure"][0]:.0f}% fid {r["fidelity_tv3"]:.3f} lock {r["lock_acc"]:.3f}')
    for m, r in out['paired'].items():
        print(m, {k: [round(x, 4) for x in v] for k, v in r.items()})


if __name__ == '__main__':
    main()
