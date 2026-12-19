"""CLIP ViT-L/14 linear probe for all 40 CelebA attributes (real train images, selected on validation; test never read).
-> runs_v2/clip_probe40/{feat_train.pt, feat_val.pt, probe40.pt, metrics.json}"""
import json
import sys
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE
import torch
import torch.nn as nn
import torch.nn.functional as F

from layout import CODE
sys.path.insert(0, str(CODE))
from t2i.clip_oracle import DATA, ClipOracle, features  # noqa: E402

OUT = (WORKSPACE / 'repro/runs_v2/clip_probe40'); OUT.mkdir(parents=True, exist_ok=True)


def main(n_train=80000):
    dev = torch.device('cuda:0')
    images, attrs = np.load(DATA/'images.npy', mmap_mode='r'), np.load(DATA/'attrs40.npy')
    sp = np.load(DATA/'splits.npz')
    tr = np.sort(np.random.default_rng(0).choice(sp['train'], n_train, replace=False)); va = np.sort(sp['validation'])
    if (OUT/'feat_train.pt').exists():
        ftr, fva = torch.load(OUT/'feat_train.pt'), torch.load(OUT/'feat_val.pt')
    else:
        model = ClipOracle().to(dev)
        ftr, fva = features(model, images, tr, dev), features(model, images, va, dev)
        torch.save(ftr, OUT/'feat_train.pt'); torch.save(fva, OUT/'feat_val.pt')
    ytr, yva = torch.tensor(attrs[tr]).to(dev), torch.tensor(attrs[va])
    X, best = ftr.to(dev), None
    for wd in (0., 1e-4, 1e-3):
        head = nn.Linear(768, 80).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=wd)
        for ep in range(30):
            perm = torch.randperm(len(X), device=dev)
            for s in range(0, len(X), 1024):
                b = perm[s:s+1024]
                loss = F.cross_entropy(head(X[b]).view(-1, 40, 2).reshape(-1, 2), ytr[b].reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred = head(fva.to(dev)).view(-1, 40, 2).argmax(-1).cpu()
        acc = (pred == yva).float().mean(0)
        bal = .5*(((pred == 1) & (yva == 1)).sum(0)/(yva == 1).sum(0).clamp_min(1)
                  + ((pred == 0) & (yva == 0)).sum(0)/(yva == 0).sum(0).clamp_min(1))
        print(f'wd {wd}: macro acc {acc.mean():.4f} macro balanced {bal.mean():.4f}', flush=True)
        if best is None or bal.mean() > best[0]:
            best = (float(bal.mean()), wd, head.state_dict(), acc, bal)
    torch.save({'head': best[2], 'k': 40}, OUT/'probe40.pt')
    names = json.load(open(DATA/'attrs40_names.json'))
    (OUT/'metrics.json').write_text(json.dumps({'wd': best[1], 'val_balanced_macro': best[0], 'n_train': n_train,
        'per_attr': {n: {'acc': float(a), 'balanced': float(b), 'prevalence': float(p)} for n, a, b, p in
                     zip(names, best[3], best[4], attrs[sp['train']].mean(0))}}, indent=1))


if __name__ == '__main__':
    main()
