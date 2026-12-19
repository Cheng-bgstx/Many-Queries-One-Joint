"""CLIP ViT-L/14 linear probe for a natural-image domain (V2_DOMAIN = sun | awa2).

Train images: split.npy == 1; selection on the held-out images (split.npy == 0), category labels can be shared across splits.
Candidates: data/{d}/candidates.json = list of label-column ids. Images: data/{d}/images224.npy (uint8 NHWC, 224).
-> runs_v2_{d}/probe/{feat.pt, probe.pt, metrics.json}
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE
import torch
import torch.nn as nn
import torch.nn.functional as F

from cub_probe import Clip224  # noqa: E402

D = os.environ['V2_DOMAIN']
DATA = (WORKSPACE / f'data/{D}'); OUT = (WORKSPACE / f'repro/runs_v2_{D}/probe')


def main():
    OUT.mkdir(parents=True, exist_ok=True); dev = 'cuda'
    pool = json.load(open(DATA/'candidates.json'))
    imgs, A, tr = np.load(DATA/'images224.npy', mmap_mode='r'), np.load(DATA/'labels.npy'), np.load(DATA/'split.npy') == 1
    m = Clip224(len(pool)).to(dev)
    if (OUT/'feat.pt').exists():
        feat = torch.load(OUT/'feat.pt')
    else:
        with torch.no_grad():
            feat = torch.cat([m.embed(torch.tensor(np.asarray(imgs[s:s+256]), device=dev).permute(0, 3, 1, 2)/255.).cpu()
                              for s in range(0, len(imgs), 256)])
        torch.save(feat, OUT/'feat.pt')
    Y = torch.tensor(A[:, pool]).long()
    Xtr, Ytr, Xte, Yte = feat[tr].to(dev), Y[tr].to(dev), feat[~tr], Y[~tr]
    best = None
    for wd in (0., 1e-4, 1e-3):
        head = nn.Linear(768, 2*len(pool)).to(dev); opt = torch.optim.AdamW(head.parameters(), 1e-2, weight_decay=wd)
        for ep in range(60):
            perm = torch.randperm(len(Xtr), device=dev)
            for s in range(0, len(Xtr), 512):
                b = perm[s:s+512]
                loss = F.cross_entropy(head(Xtr[b]).view(-1, 2), Ytr[b].reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            p = head(Xte.to(dev)).view(-1, len(pool), 2).argmax(-1).cpu()
        bal = .5*(((p == 1) & (Yte == 1)).sum(0)/(Yte == 1).sum(0).clamp_min(1) + ((p == 0) & (Yte == 0)).sum(0)/(Yte == 0).sum(0).clamp_min(1))
        print(wd, float(bal.mean()), flush=True)
        if best is None or bal.mean() > best[0]:
            best = (float(bal.mean()), wd, head.state_dict(), bal)
    names = json.load(open(DATA/'label_names.json'))
    torch.save({'head': best[2], 'pool': pool}, OUT/'probe.pt')
    (OUT/'metrics.json').write_text(json.dumps({'wd': best[1], 'per_attr': {names[i]: {'id': i, 'balanced': float(b), 'prevalence': float(A[tr, i].mean())}
                                                                              for i, b in zip(pool, best[3])}}, indent=1))
    for i, b in sorted(zip(pool, best[3].tolist()), key=lambda t: -t[1]):
        print(f'{names[i]:40s} {b:.3f} {A[tr, i].mean():.3f}')


if __name__ == '__main__':
    main()
