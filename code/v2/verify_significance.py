"""Exploratory check on all original pairs. Use analysis/paired.py for the disjoint, clustered estimates.
Reports paired bootstrap intervals and
two-sided Wilcoxon signed-rank test (SciPy default method on nonzero paired differences).
"""
import json
import sys
import numpy as np
from scipy.stats import wilcoxon

import audit_images  # noqa: E402
from core import RS  # noqa: E402


def check_pair(name, diff):
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(0)
    b = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    boot_sig = (hi < 0) or (lo > 0)
    nz = diff[diff != 0]
    p_w = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    print(f"{name:42s} mean={diff.mean():+.4f} CI=[{lo:+.4f},{hi:+.4f}] boot_sig={str(boot_sig):5s} wilcoxon_p={p_w:.2e}")


def main():
    ia = json.load(open(RS / 'internal_audit.json'))
    print("=== ALL PAIRS PLANS (dist - expand) ===")
    for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b'):
        pa_e = {r['edge']: r for r in json.load(open(RS / f'plan_audit_{m}_expand.json'))['rows']}
        pa_d = {r['edge']: r for r in json.load(open(RS / f'plan_audit_{m}_dist.json'))['rows']}
        ia_e = {r['edge']: r for r in ia[f'{m}_expand']['rows']}
        ia_d = {r['edge']: r for r in ia[f'{m}_dist']['rows']}
        E = sorted(pa_e)
        check_pair(f'{m} plan internal', [ia_d[e]['internal_exlci3'] - ia_e[e]['internal_exlci3'] for e in E])
        check_pair(f'{m} plan target', [pa_d[e]['target_exlci3'] - pa_e[e]['target_exlci3'] for e in E])
        check_pair(f'{m} plan fid', [pa_d[e]['fidelity_tv3'] - pa_e[e]['fidelity_tv3'] for e in E])

    print("\n=== ALL PAIRS IMAGES (dist - expand) ===")
    for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b'):
        de = audit_images.per_edge('sdxl-turbo', f'{m}_expand')
        dd = audit_images.per_edge('sdxl-turbo', f'{m}_dist')
        E = sorted(set(de) & set(dd))
        check_pair(f'{m} img target_exlci', [dd[e]['exlci3'] - de[e]['exlci3'] for e in E])
        check_pair(f'{m} img fid', [dd[e]['fidelity_tv3'] - de[e]['fidelity_tv3'] for e in E])
        check_pair(f'{m} img lock', [dd[e]['lock_acc'] - de[e]['lock_acc'] for e in E])

    print("\n=== DOWNSTREAM CLASSIFIER (dist - expand, images) ===")
    ds = json.load(open(RS / 'downstream_study.json'))['images']
    for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b'):
        pe_e = ds[f'{m}_expand']['per_edge']
        pe_d = ds[f'{m}_dist']['per_edge']
        E = sorted(set(pe_e) & set(pe_d), key=int)
        check_pair(f'{m} ds_img ex_flip', [pe_d[e]['ex_flip'] - pe_e[e]['ex_flip'] for e in E])
        check_pair(f'{m} ds_img ex_shift', [pe_d[e]['ex_shift'] - pe_e[e]['ex_shift'] for e in E])
        check_pair(f'{m} ds_img real_bacc', [pe_d[e]['real_bacc'] - pe_e[e]['real_bacc'] for e in E])


if __name__ == '__main__':
    main()
