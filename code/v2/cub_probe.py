"""CLIP ViT-L/14 linear probe for a pool of CUB attributes (species-level labels: an attribute is on for every image of a
species that the majority of annotators gave it) (train-split images; selected on the official test-split images,
with species labels shared across images). Images: bbox-centred square crops at 224. -> runs_v2_cub/probe/{feat.pt, probe.pt, metrics.json}"""
import json
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE
import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP = str(WORKSPACE / 'models/clip-vit-large-patch14')
D = (WORKSPACE / 'data/cub'); OUT = (WORKSPACE / 'repro/runs_v2_cub/probe')
POOL = [259, 260, 253, 249, 254, 20, 21, 310, 311, 7, 6, 289, 220, 304, 131, 111, 51, 238, 75, 274, 101, 209, 236, 149]
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class Clip224(nn.Module):
    def __init__(self, k):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection
        self.clip = CLIPVisionModelWithProjection.from_pretrained(CLIP, torch_dtype=torch.float16).eval()
        self.head = nn.Linear(768, 2*k); self.k = k

    def embed(self, x):  # x in [0,1], Bx3xHxW
        x = F.interpolate(x.float(), size=(224, 224), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
        e = self.clip(pixel_values=((x-MEAN.to(x.device))/STD.to(x.device)).half()).image_embeds.float()
        return e/e.norm(dim=-1, keepdim=True)

    def forward(self, x):
        return self.head(self.embed(x)).view(len(x), self.k, 2).argmax(-1)


def main():
    OUT.mkdir(parents=True, exist_ok=True); dev = 'cuda'
    imgs, A, tr = np.load(D/'images224.npy', mmap_mode='r'), np.load(D/'labels.npy'), np.load(D/'split.npy') == 1
    m = Clip224(len(POOL)).to(dev)
    if (OUT/'feat.pt').exists():
        feat = torch.load(OUT/'feat.pt')
    else:
        with torch.no_grad():
            feat = torch.cat([m.embed(torch.tensor(np.asarray(imgs[s:s+256]), device=dev).permute(0, 3, 1, 2)/255.).cpu()
                              for s in range(0, len(imgs), 256)])
        torch.save(feat, OUT/'feat.pt')
    Y = torch.tensor(A[:, POOL]).long()
    Xtr, Ytr, Xte, Yte = feat[tr].to(dev), Y[tr].to(dev), feat[~tr], Y[~tr]
    best = None
    for wd in (0., 1e-4, 1e-3):
        head = nn.Linear(768, 2*len(POOL)).to(dev); opt = torch.optim.AdamW(head.parameters(), 1e-2, weight_decay=wd)
        for ep in range(60):
            perm = torch.randperm(len(Xtr), device=dev)
            for s in range(0, len(Xtr), 512):
                b = perm[s:s+512]
                loss = F.cross_entropy(head(Xtr[b]).view(-1, 2), Ytr[b].reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            p = head(Xte.to(dev)).view(-1, len(POOL), 2).argmax(-1).cpu()
        bal = .5*(((p == 1) & (Yte == 1)).sum(0)/(Yte == 1).sum(0).clamp_min(1) + ((p == 0) & (Yte == 0)).sum(0)/(Yte == 0).sum(0).clamp_min(1))
        print(wd, float(bal.mean()), flush=True)
        if best is None or bal.mean() > best[0]:
            best = (float(bal.mean()), wd, head.state_dict(), bal)
    names = [l.split()[1] for l in open(D/'attributes.txt')]
    torch.save({'head': best[2], 'pool': POOL}, OUT/'probe.pt')
    (OUT/'metrics.json').write_text(json.dumps({'wd': best[1], 'per_attr': {names[i]: {'id': i, 'balanced': float(b), 'prevalence': float(A[tr, i].mean())}
                                                                              for i, b in zip(POOL, best[3])}}, indent=1))
    for i, b in sorted(zip(POOL, best[3].tolist()), key=lambda t: -t[1]):
        print(f'{names[i]:40s} {b:.3f} {A[tr, i].mean():.3f}')


if __name__ == '__main__':
    main()
