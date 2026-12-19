"""Downstream synthetic-data classifier study (audit item #10, 64 CelebA test pairs).

A practitioner builds a synthetic training set for a partial specification a_S to train a binary
classifier predicting an open attribute y in S_bar \\ {r} from the remaining open attributes.
They can collect 500 synthetic examples either by:
  (1) issuing the coarse request a_S directly (D_coarse), or
  (2) stratifying by a refining attribute r at target weights q*(r | a_S) and pooling (D_mix1).
An independent stratified replicate (D_mix2) calibrates finite-sample training variance.

We fit an L2-regularized logistic regression classifier on each synthetic dataset and evaluate on
REAL CelebA test-split records matching a_S. We report:
  - ex_flip   : excess decision flip rate on real test records, P(y_hat_coarse != y_hat_mix1) - P(y_hat_mix1 != y_hat_mix2)
  - ex_shift  : excess probability shift on real test records, E|p_coarse - p_mix1| - E|p_mix1 - p_mix2|
  - raw_flip  : raw decision flip rate P(y_hat_coarse != y_hat_mix1)
  - null_flip : replicate flip rate P(y_hat_mix1 != y_hat_mix2)
  - real_bacc : balanced accuracy of f_coarse on real test records
  - real_brier: Brier score of f_coarse on real test records (lower is better)

Run for both declared plans (plans_*.npz) and rendered SDXL-Turbo images (img_sdxl-turbo_*/edge*.npz).
-> results_v2/downstream_study.json
"""
import json
import sys
import numpy as np

from core import ATTRS, RS, labels  # noqa: E402

EDGES = json.load(open(RS / 'edges_test.json'))
K = len(ATTRS)
N = 500


def fit_predict_proba(X_tr, y_tr, X_te, l2=1.0):
    """Exact L2-regularized logistic regression via Newton-IRLS (equivalent to sklearn C=1/l2)."""
    u = np.unique(y_tr)
    if len(u) < 2:
        return np.full(len(X_te), float(u[0]), dtype=np.float64)
    n, d = X_tr.shape
    Xb = np.hstack([np.ones((n, 1), dtype=np.float64), X_tr.astype(np.float64)])
    y = y_tr.astype(np.float64)
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag([0.0] + [l2] * d)
    for _ in range(15):
        z = np.clip(Xb @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        W = np.clip(p * (1.0 - p), 1e-6, None)
        g = Xb.T @ (p - y) + reg @ w
        H = (Xb.T * W) @ Xb + reg
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    Xtb = np.hstack([np.ones((len(X_te), 1), dtype=np.float64), X_te.astype(np.float64)])
    return 1.0 / (1.0 + np.exp(-np.clip(Xtb @ w, -30.0, 30.0)))


def eval_stream_triple(dc, dm1, dm2, real_te, e):
    S = [int(k) for k in e['coarse']]
    r = e['refinement_factor']
    open_cols = [k for k in range(K) if k not in S]
    targets = [k for k in open_cols if k != r]

    mask = np.ones(len(real_te), dtype=bool)
    for k_str, v in e['coarse'].items():
        mask &= (real_te[:, int(k_str)] == v)
    X_real = real_te[mask]
    if len(X_real) < 10:
        return None

    raw_flips, null_flips, ex_flips = [], [], []
    raw_shifts, null_shifts, ex_shifts = [], [], []
    baccs, briers = [], []

    for y_col in targets:
        y_real = X_real[:, y_col]
        if (y_real == 0).sum() < 5 or (y_real == 1).sum() < 5:
            continue
        feat_cols = [k for k in open_cols if k != y_col]
        X_te = X_real[:, feat_cols]

        p_c = fit_predict_proba(dc[:, feat_cols], dc[:, y_col], X_te)
        p_1 = fit_predict_proba(dm1[:, feat_cols], dm1[:, y_col], X_te)
        p_2 = fit_predict_proba(dm2[:, feat_cols], dm2[:, y_col], X_te)

        yh_c = (p_c >= 0.5).astype(np.int64)
        yh_1 = (p_1 >= 0.5).astype(np.int64)
        yh_2 = (p_2 >= 0.5).astype(np.int64)

        rf = float((yh_c != yh_1).mean())
        nf = float((yh_1 != yh_2).mean())
        rs = float(np.abs(p_c - p_1).mean())
        ns = float(np.abs(p_1 - p_2).mean())

        pos = (y_real == 1)
        neg = ~pos
        bacc = 0.5 * (float((yh_c[pos] == 1).mean()) + float((yh_c[neg] == 0).mean()))
        brier = float(((p_c - y_real) ** 2).mean())

        raw_flips.append(rf)
        null_flips.append(nf)
        ex_flips.append(rf - nf)
        raw_shifts.append(rs)
        null_shifts.append(ns)
        ex_shifts.append(rs - ns)
        baccs.append(bacc)
        briers.append(brier)

    if not ex_flips:
        return None
    return {
        'raw_flip': float(np.mean(raw_flips)),
        'null_flip': float(np.mean(null_flips)),
        'ex_flip': float(np.mean(ex_flips)),
        'raw_shift': float(np.mean(raw_shifts)),
        'null_shift': float(np.mean(null_shifts)),
        'ex_shift': float(np.mean(ex_shifts)),
        'real_bacc': float(np.mean(baccs)),
        'real_brier': float(np.mean(briers)),
        'n_targets': len(ex_flips),
        'n_real': int(len(X_real)),
    }


def boot_ci(vals, B=2000, seed=0):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    means = arr[idx].mean(1)
    return [float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    real_te = labels('test')
    out = {'plans': {}, 'images': {}}

    plan_arms = [
        'qwen2.5-3b_expand', 'qwen2.5-3b_dist', 'qwen2.5-3b-pooled_dist',
        'llama3.1-8b_expand', 'llama3.1-8b_dist', 'llama3.1-8b-pooled_dist',
        'qwen3-8b_expand', 'qwen3-8b_dist', 'qwen3-8b-pooled_dist',
        'pcd_data', 'oracle',
    ]
    print('=== PLANS ===', flush=True)
    for arm in plan_arms:
        p = RS / f'plans_{arm}.npz'
        if not p.exists():
            continue
        z = np.load(p)
        per_edge = {}
        for e in EDGES:
            eid = e['id']
            res = eval_stream_triple(
                z[f'e{eid}_coarse'][:N].astype(np.int64),
                z[f'e{eid}_mix1'][:N].astype(np.int64),
                z[f'e{eid}_mix2'][:N].astype(np.int64),
                real_te, e,
            )
            if res is not None:
                per_edge[str(eid)] = res
        keys = sorted(per_edge, key=int)
        summary = {m: boot_ci([per_edge[k][m] for k in keys]) for m in
                   ('ex_flip', 'raw_flip', 'null_flip', 'ex_shift', 'real_bacc', 'real_brier')}
        out['plans'][arm] = {'n_edges': len(keys), 'summary': summary, 'per_edge': per_edge}
        print(f"{arm:26s} edges={len(keys)} ex_flip={summary['ex_flip'][0]:.4f} raw={summary['raw_flip'][0]:.4f} "
              f"ex_shift={summary['ex_shift'][0]:.4f} bacc={summary['real_bacc'][0]:.4f} brier={summary['real_brier'][0]:.4f}", flush=True)

    img_arms = [
        'direct',
        'qwen2.5-3b_expand', 'qwen2.5-3b_dist', 'qwen2.5-3b-pooled_dist',
        'llama3.1-8b_expand', 'llama3.1-8b_dist', 'llama3.1-8b-pooled_dist',
        'qwen3-8b_expand', 'qwen3-8b_dist', 'qwen3-8b-pooled_dist',
        'pcd_data', 'oracle',
    ]
    print('=== IMAGES (SDXL-Turbo) ===', flush=True)
    for arm in img_arms:
        d = RS / f'img_sdxl-turbo_{arm}'
        if not d.exists() or len(list(d.glob('edge*.npz'))) < 64:
            print(f"{arm:26s} SKIP (not all 64 edges yet)", flush=True)
            continue
        per_edge = {}
        for e in EDGES:
            eid = e['id']
            z = np.load(d / f'edge{eid:03d}.npz')
            res = eval_stream_triple(
                z['dec_coarse'][:N].astype(np.int64),
                z['dec_mix1'][:N].astype(np.int64),
                z['dec_mix2'][:N].astype(np.int64),
                real_te, e,
            )
            if res is not None:
                per_edge[str(eid)] = res
        keys = sorted(per_edge, key=int)
        summary = {m: boot_ci([per_edge[k][m] for k in keys]) for m in
                   ('ex_flip', 'raw_flip', 'null_flip', 'ex_shift', 'real_bacc', 'real_brier')}
        out['images'][arm] = {'n_edges': len(keys), 'summary': summary, 'per_edge': per_edge}
        print(f"{arm:26s} edges={len(keys)} ex_flip={summary['ex_flip'][0]:.4f} raw={summary['raw_flip'][0]:.4f} "
              f"ex_shift={summary['ex_shift'][0]:.4f} bacc={summary['real_bacc'][0]:.4f} brier={summary['real_brier'][0]:.4f}", flush=True)

    # Paired diffs (dist - expand)
    out['paired'] = {'plans': {}, 'images': {}}
    for mode in ('plans', 'images'):
        for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b'):
            ea, da = f'{m}_expand', f'{m}_dist'
            if ea in out[mode] and da in out[mode]:
                ks = sorted(set(out[mode][ea]['per_edge']) & set(out[mode][da]['per_edge']), key=int)
                out['paired'][mode][m] = {
                    met: boot_ci([out[mode][da]['per_edge'][k][met] - out[mode][ea]['per_edge'][k][met] for k in ks])
                    for met in ('ex_flip', 'ex_shift', 'real_bacc', 'real_brier')
                }
                print(f"PAIRED {mode} {m:12s} d_ex_flip={out['paired'][mode][m]['ex_flip']} "
                      f"d_ex_shift={out['paired'][mode][m]['ex_shift']} d_bacc={out['paired'][mode][m]['real_bacc']}", flush=True)

    (RS / 'downstream_study.json').write_text(json.dumps(out, indent=1))
    print('Saved results_v2/downstream_study.json', flush=True)


if __name__ == '__main__':
    main()
