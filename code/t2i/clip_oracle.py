"""CLIP feature extraction for v2/clip_probe40.py."""
from pathlib import Path
import numpy as np
import torch
from v2.layout import ROOT as WORKSPACE
import torch.nn as nn
import torch.nn.functional as F

CLIP = (WORKSPACE / 'models/clip-vit-large-patch14')
DATA = (WORKSPACE / 'data/celeba64')
OUT = (WORKSPACE / 'repro/runs_celeba/clip_probe')
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class ClipOracle(nn.Module):
    def __init__(self, k=8):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection
        self.clip = CLIPVisionModelWithProjection.from_pretrained(CLIP, torch_dtype=torch.float16).eval()
        self.head = nn.Linear(768, 2*k)
        self.k = k

    def embed(self, x):
        x = F.interpolate((x.float()+1)/2, size=(224, 224), mode='bicubic', align_corners=False).clamp(0, 1)
        x = (x-MEAN.to(x.device))/STD.to(x.device)
        e = self.clip(pixel_values=x.half()).image_embeds.float()
        return e/e.norm(dim=-1, keepdim=True)

    def forward(self, x):
        z = self.head(self.embed(x)).view(len(x), self.k, 2)
        return [z[:, i] for i in range(self.k)]


def load_clip_oracle(path, dev):
    o = ClipOracle()
    o.head.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['head'])
    return o.to(dev).eval()


@torch.no_grad()
def features(model, images, idx, dev, batch=500):
    out = []
    for s in range(0, len(idx), batch):
        x = torch.tensor(np.asarray(images[np.sort(idx[s:s+batch])]), device=dev).permute(0, 3, 1, 2).float()/127.5-1
        out.append(model.embed(x).cpu())
    return torch.cat(out)


