"""Stage B: render every plan stream of an arm with a T2I model and decode it with the frozen CLIP oracle (16 attributes).

Diffusion noise is shared across arms: one generator per (edge, stream), consumed in fixed-size batches, so image i of a
stream gets the same initial noise under every planner. Direct renders the partial request (coarse) or the request plus the
drawn value of r (mixture streams); every other arm renders its complete plan.

Usage: python render.py ARM [--t2i sdxl-turbo] [--edges a:b]  -> results_v2/img_{t2i}_{arm}/edge{id}.npz (resumable)
"""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from layout import CODE
sys.path.insert(0, str(CODE))
from core import ATTRS, NAMES40, NATURAL, RS, RUNS, SPECS, DOMAIN, ev_of, prompt  # noqa: E402
from t2i.clip_oracle import ClipOracle  # noqa: E402
from t2i.evaluate_t2i import load_t2i  # noqa: E402

EDGES = json.load(open(RS/'edges_test.json'))
K, N, BATCH = len(ATTRS), int(os.environ.get('V2_N', 500)), int(os.environ.get('V2_BATCH', 25))


def load_oracle(dev):
    if NATURAL:  # domain oracle on the full 224 image, input in [0,1]
        from cub_probe import Clip224
        c = torch.load(RUNS/'probe/probe.pt', map_location='cpu', weights_only=False)
        o = Clip224(len(c['pool'])); o.head.load_state_dict(c['head']); o = o.to(dev).eval()
        sel = [c['pool'].index(SPECS[DOMAIN][n][0]) for n in ATTRS]
        return lambda x: o(x)[:, sel]
    o = ClipOracle(k=40)
    o.head.load_state_dict(torch.load(RUNS/'clip_probe40/probe40.pt', map_location='cpu', weights_only=False)['head'])
    o = o.to(dev).eval()
    sel = [NAMES40.index(n) for n in ATTRS]
    return lambda x: torch.stack([z.argmax(1) for z in o(x)], 1)[:, sel]


def stream_prompts(arm, e, z, s):
    if arm == 'direct':
        if s == 'coarse':
            ev = ev_of(e); rv = [None]*N
        else:
            rv = z[f'e{e["id"]}_rv{s[-1]}']
        out = []
        for v in rv:
            ev = ev_of(e, None if v is None else int(v))
            st, mk = np.zeros(K, int), np.zeros(K, bool)
            for i, val in ev.items():
                st[i], mk[i] = val, True
            out.append(prompt(st, mk))
        return out
    return [prompt(x, np.ones(K, bool), complete=True) for x in z[f'e{e["id"]}_{s}']]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm'); ap.add_argument('--t2i', default='sdxl-turbo'); ap.add_argument('--edges', default='0:64')
    ap.add_argument('--steps', type=int, default=2); ap.add_argument('--res', type=int, default=512)
    args = ap.parse_args()
    dev = torch.device('cuda:0')
    out = RS/f'img_{args.t2i}_{args.arm}'; out.mkdir(exist_ok=True)
    # Direct needs only the shared r draws, which every plan file carries
    z = np.load(RS/f'plans_{"oracle" if args.arm == "direct" else args.arm}.npz')
    pipe, oracle = load_t2i(args.t2i, dev), load_oracle(dev)
    a, b = map(int, args.edges.split(':'))
    for e in EDGES[a:b]:
        f = out/f'edge{e["id"]:03d}.npz'
        if f.exists():
            continue
        save = {}
        for si, s in enumerate(('coarse', 'mix1', 'mix2')):
            prompts = stream_prompts(args.arm, e, z, s)
            g = torch.Generator(device=dev).manual_seed(int(np.random.default_rng([e['id'], si, 7]).integers(2**62)))
            dec, thumbs = [], []
            for i in range(0, N, BATCH):
                kw = dict(num_inference_steps=args.steps, guidance_scale=0.0, height=args.res, width=args.res,
                          generator=g, output_type='pt')
                im = pipe(prompt=prompts[i:i+BATCH], **kw).images
                if NATURAL:
                    px = (F.interpolate(im.float(), size=(224, 224), mode='bicubic', antialias=True).clamp(0, 1)*255).round().byte()
                    dec.append(oracle(px.float()/255).cpu().numpy())
                    px = F.interpolate(px.float(), size=(64, 64), mode='area').round().byte()
                else:
                    c = int(args.res*.7); o = (args.res-c)//2
                    x = F.interpolate(im[:, :, o:o+c, o:o+c].float(), size=(64, 64), mode='bicubic', antialias=True).clamp(0, 1)
                    px = (x*255).round().byte()
                    dec.append(oracle(px.float()/127.5-1).cpu().numpy())
                if i == 0:
                    thumbs = px[:8].permute(0, 2, 3, 1).cpu().numpy()
            save[f'dec_{s}'] = np.concatenate(dec).astype(np.int8)
            save[f'thumb_{s}'] = thumbs
        np.savez_compressed(f, **save)
        print(args.arm, e['id'], flush=True)


if __name__ == '__main__':
    main()
