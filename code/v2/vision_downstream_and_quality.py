"""True vision-model downstream synthetic-data classifier + SDXL-Turbo image quality (CLIP Fréchet Distance).

On 32 CelebA test pairs (N=200 SDXL-Turbo images per stream: coarse, mix1, mix2), extracts frozen
CLIP ViT-L/14 768-dim image embeddings for:
  direct, llama3.1-8b_expand, llama3.1-8b_dist, oracle
and evaluates directly on REAL CelebA test images (data/celeba64/images.npy, splits.npz['test']):
  1. Image Quality: CLIP-feature Fréchet Distance (cFID) and per-edge cosine similarity to real test portraits.
  2. Vision Downstream Classifier: L2-regularized logistic classifier trained on the 768-dim CLIP embeddings
     of the 200 generated SDXL-Turbo images (supervised by declared prompt labels for planned arms, and also
     by oracle labels for all arms including Direct), evaluated on REAL CelebA test images matching a_S.
     Measures excess prediction flip rate, excess probability shift (coarse vs stratified collection, minus
     independent stratified replicate), and real-image balanced accuracy / Brier score.

Usage:
  python vision_downstream_and_quality.py extract ARM
  python vision_downstream_and_quality.py eval
-> results_v2/vision_downstream_quality.json
"""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F

from layout import CODE
sys.path.insert(0, str(CODE))
from core import ATTRS, DATA, NAMES40, RS, RUNS, labels  # noqa: E402
from render import stream_prompts  # noqa: E402
from t2i.clip_oracle import ClipOracle  # noqa: E402
from t2i.evaluate_t2i import load_t2i  # noqa: E402

EDGES = json.load(open(RS / 'edges_test.json'))[:32]
K = len(ATTRS)
N = 200
BATCH = 25


@torch.no_grad()
def extract_arm(arm):
    out_path = RUNS / f'vision_emb_{arm}.npz'
    if out_path.exists():
        print(f'{arm}: already exists at {out_path}', flush=True)
        return
    dev = torch.device('cuda:0')
    z = np.load(RS / f'plans_{"oracle" if arm == "direct" else arm}.npz')
    pipe = load_t2i('sdxl-turbo', dev)
    oracle = ClipOracle(k=40)
    oracle.head.load_state_dict(torch.load(RUNS / 'clip_probe40/probe40.pt', map_location='cpu', weights_only=False)['head'])
    oracle = oracle.to(dev).eval()
    sel = [NAMES40.index(n) for n in ATTRS]

    save = {}
    for e in EDGES:
        eid = e['id']
        for si, s in enumerate(('coarse', 'mix1', 'mix2')):
            prompts = stream_prompts(arm, e, z, s)[:N]
            g = torch.Generator(device=dev).manual_seed(int(np.random.default_rng([eid, si, 7]).integers(2**62)))
            embs, decs = [], []
            for i in range(0, N, BATCH):
                im = pipe(prompt=prompts[i:i + BATCH], num_inference_steps=2, guidance_scale=0.0,
                          height=512, width=512, generator=g, output_type='pt').images
                c = int(512 * 0.7)
                o = (512 - c) // 2
                x = F.interpolate(im[:, :, o:o + c, o:o + c].float(), size=(64, 64), mode='bicubic', antialias=True).clamp(0, 1)
                px = (x * 255).round().byte()
                inp = px.float() / 127.5 - 1.0
                emb = oracle.embed(inp)
                logits = oracle.head(emb).view(len(emb), 40, 2)
                dec = logits.argmax(-1)[:, sel]
                embs.append(emb.half().cpu().numpy())
                decs.append(dec.cpu().numpy().astype(np.int8))
            save[f'e{eid}_{s}_emb'] = np.concatenate(embs, axis=0)
            save[f'e{eid}_{s}_dec'] = np.concatenate(decs, axis=0)
        print(f'extract {arm} edge {eid}', flush=True)
    tmp = out_path.with_suffix('.tmp.npz')
    np.savez(tmp, **save)
    tmp.replace(out_path)
    print(f'saved {out_path}', flush=True)


@torch.no_grad()
def get_real_test_embeddings():
    cache = RUNS / 'vision_emb_real_test.npz'
    if cache.exists():
        z = np.load(cache)
        return z['emb'].astype(np.float32), z['y'].astype(np.int64)
    dev = torch.device('cuda:0')
    oracle = ClipOracle(k=40).to(dev).eval()
    imgs = np.load(DATA / 'images.npy', mmap_mode='r')
    te_idx = np.load(DATA / 'splits.npz')['test']
    y_te = labels('test')
    embs = []
    for s in range(0, len(te_idx), 512):
        idx = te_idx[s:s + 512]
        x = torch.tensor(np.asarray(imgs[idx]), device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        embs.append(oracle.embed(x).half().cpu().numpy())
    E = np.concatenate(embs, axis=0)
    np.savez(cache, emb=E, y=y_te.astype(np.int8))
    return E.astype(np.float32), y_te.astype(np.int64)


def frechet_distance(X, Y):
    """Exact Fréchet distance between two sets of embeddings via symmetric eigendecomposition."""
    mu1, mu2 = X.mean(0, dtype=np.float64), Y.mean(0, dtype=np.float64)
    s1 = np.cov(X.astype(np.float64), rowvar=False)
    s2 = np.cov(Y.astype(np.float64), rowvar=False)
    diff = mu1 - mu2
    # Compute Tr((s1^{1/2} s2 s1^{1/2})^{1/2}) safely via eigh
    w1, v1 = np.linalg.eigh(s1)
    w1 = np.clip(w1, 0.0, None)
    s1_half = (v1 * np.sqrt(w1)) @ v1.T
    prod = s1_half @ s2 @ s1_half
    prod = 0.5 * (prod + prod.T)
    wp = np.linalg.eigvalsh(prod)
    tr_covmean = float(np.sqrt(np.clip(wp, 0.0, None)).sum())
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean)


def fit_clip_logreg_gpu(X_tr, y_tr, X_te, l2=1.0):
    """Fast GPU L2-regularized logistic regression on 768-dim CLIP embeddings via L-BFGS / Newton-CG."""
    u = np.unique(y_tr)
    if len(u) < 2:
        return np.full(len(X_te), float(u[0]), dtype=np.float64)
    # Use dual/primal Newton in float64 on GPU (768x768 solve is <1ms on RTX 5090, or exact on n=200 via Woodbury!)
    # Since n=200 < d=768, work directly in torch float64 on CUDA: 769x769 solve takes 0.2ms!
    dev = torch.device('cuda:0')
    Xt = torch.tensor(X_tr, dtype=torch.float64, device=dev)
    Xb = torch.cat([torch.ones((len(Xt), 1), dtype=torch.float64, device=dev), Xt], dim=1)
    yt = torch.tensor(y_tr, dtype=torch.float64, device=dev)
    w = torch.zeros(Xb.shape[1], dtype=torch.float64, device=dev)
    reg = torch.full((Xb.shape[1],), l2, dtype=torch.float64, device=dev)
    reg[0] = 0.0
    for _ in range(15):
        z = (Xb @ w).clamp(-30.0, 30.0)
        p = torch.sigmoid(z)
        W = (p * (1.0 - p)).clamp(min=1e-6)
        g = Xb.T @ (p - yt) + reg * w
        H = (Xb.T * W) @ Xb
        H.diagonal().add_(reg)
        step = torch.linalg.solve(H, g)
        w = w - step
        if step.abs().max().item() < 1e-6:
            break
    Xte = torch.tensor(X_te, dtype=torch.float64, device=dev)
    Xteb = torch.cat([torch.ones((len(Xte), 1), dtype=torch.float64, device=dev), Xte], dim=1)
    return torch.sigmoid((Xteb @ w).clamp(-30.0, 30.0)).cpu().numpy()


def boot_ci(vals, B=5000, seed=0):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    means = arr[idx].mean(1)
    return [float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate_all():
    E_real, Y_real = get_real_test_embeddings()
    arms = ['direct', 'llama3.1-8b_expand', 'llama3.1-8b_dist', 'oracle']
    out = {'edges': len(EDGES), 'n_per_stream': N, 'quality': {}, 'downstream_declared': {}, 'downstream_oracle_label': {}, 'paired': {}}

    # Pre-index real test masks per edge
    edge_real = {}
    for e in EDGES:
        mask = np.ones(len(Y_real), dtype=bool)
        for k_str, v in e['coarse'].items():
            mask &= (Y_real[:, int(k_str)] == v)
        edge_real[e['id']] = (E_real[mask], Y_real[mask])

    for arm in arms:
        emb_path = RUNS / f'vision_emb_{arm}.npz'
        if not emb_path.exists():
            print(f'Missing {emb_path}, skipping', flush=True)
            continue
        z = np.load(emb_path)
        plans = np.load(RS / f'plans_{arm}.npz') if arm != 'direct' else None

        # 1. Image quality: global CLIP-FD (scaled x1000 for readability, plus raw) & conditional mean cosine sim
        all_coarse = np.concatenate([z[f'e{e["id"]}_coarse_emb'].astype(np.float32) for e in EDGES], axis=0)
        cfid = frechet_distance(all_coarse, E_real)
        cos_sims = []
        for e in EDGES:
            Er, _ = edge_real[e['id']]
            if len(Er) < 5:
                continue
            eg = z[f'e{e["id"]}_coarse_emb'].astype(np.float32)
            # cosine between mean synthetic and mean real embeddings for this condition
            mg = eg.mean(0); mr = Er.mean(0)
            cos_sims.append(float((mg @ mr) / (np.linalg.norm(mg) * np.linalg.norm(mr) + 1e-8)))
        out['quality'][arm] = {'clip_fd': cfid, 'clip_fd_x100': cfid * 100.0, 'cond_mean_cos': boot_ci(cos_sims)}
        print(f'QUALITY {arm:20s}: CLIP-FD={cfid:.5f} (x100={cfid*100:.2f}), cond_cos={np.mean(cos_sims):.4f}', flush=True)

        # 2. Downstream vision classifiers (both oracle-labeled and declared-plan-labeled)
        for label_mode in ('declared', 'oracle_label'):
            if label_mode == 'declared' and plans is None:
                continue
            per_edge = {}
            for e in EDGES:
                eid = e['id']
                Er, Yr = edge_real[eid]
                if len(Er) < 10:
                    continue
                S = [int(k) for k in e['coarse']]
                r = e['refinement_factor']
                targets = [k for k in range(K) if k not in S and k != r]

                Xc = z[f'e{eid}_coarse_emb'].astype(np.float32)
                X1 = z[f'e{eid}_mix1_emb'].astype(np.float32)
                X2 = z[f'e{eid}_mix2_emb'].astype(np.float32)
                if label_mode == 'declared':
                    Yc = plans[f'e{eid}_coarse'][:N].astype(np.int64)
                    Y1 = plans[f'e{eid}_mix1'][:N].astype(np.int64)
                    Y2 = plans[f'e{eid}_mix2'][:N].astype(np.int64)
                else:
                    Yc = z[f'e{eid}_coarse_dec'].astype(np.int64)
                    Y1 = z[f'e{eid}_mix1_dec'].astype(np.int64)
                    Y2 = z[f'e{eid}_mix2_dec'].astype(np.int64)

                ex_flips, ex_shifts, baccs, briers = [], [], [], []
                for y_col in targets:
                    yr = Yr[:, y_col]
                    if (yr == 0).sum() < 5 or (yr == 1).sum() < 5:
                        continue
                    pc = fit_clip_logreg_gpu(Xc, Yc[:, y_col], Er)
                    p1 = fit_clip_logreg_gpu(X1, Y1[:, y_col], Er)
                    p2 = fit_clip_logreg_gpu(X2, Y2[:, y_col], Er)
                    yhc, yh1, yh2 = (pc >= 0.5).astype(int), (p1 >= 0.5).astype(int), (p2 >= 0.5).astype(int)
                    ex_flips.append(float((yhc != yh1).mean() - (yh1 != yh2).mean()))
                    ex_shifts.append(float(np.abs(pc - p1).mean() - np.abs(p1 - p2).mean()))
                    pos = (yr == 1); neg = ~pos
                    baccs.append(0.5 * (float((yhc[pos] == 1).mean()) + float((yhc[neg] == 0).mean())))
                    briers.append(float(((pc - yr) ** 2).mean()))
                if ex_flips:
                    per_edge[str(eid)] = {
                        'ex_flip': float(np.mean(ex_flips)),
                        'ex_shift': float(np.mean(ex_shifts)),
                        'real_bacc': float(np.mean(baccs)),
                        'real_brier': float(np.mean(briers)),
                    }
            ks = sorted(per_edge, key=int)
            summary = {m: boot_ci([per_edge[k][m] for k in ks]) for m in ('ex_flip', 'ex_shift', 'real_bacc', 'real_brier')}
            out[f'downstream_{label_mode}'][arm] = {'n_edges': len(ks), 'summary': summary, 'per_edge': per_edge}
            print(f'VISION-{label_mode:12s} {arm:20s}: ex_flip={summary["ex_flip"][0]:.4f} '
                  f'ex_shift={summary["ex_shift"][0]:.4f} bacc={summary["real_bacc"][0]:.4f} brier={summary["real_brier"][0]:.4f}', flush=True)

    # Paired comparisons for Llama dist - expand
    for label_mode in ('declared', 'oracle_label'):
        blk = out[f'downstream_{label_mode}']
        if 'llama3.1-8b_expand' in blk and 'llama3.1-8b_dist' in blk:
            ks = sorted(set(blk['llama3.1-8b_expand']['per_edge']) & set(blk['llama3.1-8b_dist']['per_edge']), key=int)
            out['paired'][label_mode] = {
                m: boot_ci([blk['llama3.1-8b_dist']['per_edge'][k][m] - blk['llama3.1-8b_expand']['per_edge'][k][m] for k in ks])
                for m in ('ex_flip', 'ex_shift', 'real_bacc', 'real_brier')
            }
            print(f'PAIRED {label_mode}:', out['paired'][label_mode], flush=True)

    (RS / 'vision_downstream_quality.json').write_text(json.dumps(out, indent=1))
    print('Saved results_v2/vision_downstream_quality.json', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'extract':
        extract_arm(sys.argv[2])
    elif cmd == 'eval':
        evaluate_all()
    else:
        raise ValueError(cmd)
