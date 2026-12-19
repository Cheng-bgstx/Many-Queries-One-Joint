"""Render RAW unconstrained free-text captions (captions_{model}_test.json) directly with SDXL-Turbo.

Uses the exact same shared r draws (np.random.default_rng([edge_id, 99])), exact same shared diffusion
initial noise (np.random.default_rng([edge_id, stream_idx, 7])), and exact same frozen CLIP ViT-L/14
oracle as render.py, so this arm is paired edge-for-edge and noise-for-noise with direct, oracle, and
the distilled free-text joint.

Usage: V2_N=250 python render_freetext_raw.py llama3.1-8b [--edges 0:64]
-> results_v2/img_sdxl-turbo_{model}_freetext_raw/edge{id:03d}.npz
"""
import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

from layout import CODE
sys.path.insert(0, str(CODE))
from core import RS, ev_of  # noqa: E402
from render import load_oracle  # noqa: E402
from t2i.evaluate_t2i import load_t2i  # noqa: E402

EDGES = json.load(open(RS / 'edges_test.json'))
N = int(os.environ.get('V2_N', 250))
BATCH = int(os.environ.get('V2_BATCH', 25))


def key_of(ev):
    return json.dumps({str(i): ev[i] for i in sorted(ev)})


def raw_stream_prompts(caps, e, s, rv_draws):
    used = {}

    def take(ev, n):
        k = key_of(ev)
        i = used.get(k, 0)
        pool = caps[k]
        if i + n > len(pool):
            raise RuntimeError(f'caption pool exhausted for {k}: need {i+n}, have {len(pool)}')
        used[k] = i + n
        return pool[i:i + n]

    if s == 'coarse':
        return take(ev_of(e), N)

    # For mix1/mix2, consume fresh captions disjoint from coarse (and disjoint between mix1/mix2)
    rv = rv_draws[0 if s == 'mix1' else 1]
    # Advance offset if mix2 so mix1 and mix2 use distinct captions
    if s == 'mix2':
        for v in (0, 1):
            c1 = int((rv_draws[0] == v).sum())
            used[key_of(ev_of(e, v))] = c1
    out = [None] * N
    for v in (0, 1):
        idx = np.flatnonzero(rv == v)
        if len(idx):
            chosen = take(ev_of(e, v), len(idx))
            for pos, txt in zip(idx, chosen):
                out[int(pos)] = txt
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--t2i', default='sdxl-turbo')
    ap.add_argument('--edges', default='0:64')
    ap.add_argument('--steps', type=int, default=2)
    ap.add_argument('--res', type=int, default=512)
    args = ap.parse_args()

    dev = torch.device('cuda:0')
    caps = json.load(open(RS / f'captions_{args.model}_test.json'))
    arm = f'{args.model}_freetext_raw'
    out = RS / f'img_{args.t2i}_{arm}'
    out.mkdir(exist_ok=True)
    pipe, oracle = load_t2i(args.t2i, dev), load_oracle(dev)

    a, b = map(int, args.edges.split(':'))
    for e in EDGES[a:b]:
        f = out / f'edge{e["id"]:03d}.npz'
        if f.exists():
            continue
        shared = np.random.default_rng([e['id'], 99])
        rv_draws = [shared.random(N) < e['q_r1'] for _ in range(2)]
        save = {}
        for si, s in enumerate(('coarse', 'mix1', 'mix2')):
            prompts = raw_stream_prompts(caps, e, s, rv_draws)
            g = torch.Generator(device=dev).manual_seed(int(np.random.default_rng([e['id'], si, 7]).integers(2**62)))
            dec, thumbs = [], []
            for i in range(0, N, BATCH):
                kw = dict(num_inference_steps=args.steps, guidance_scale=0.0, height=args.res, width=args.res,
                          generator=g, output_type='pt')
                im = pipe(prompt=prompts[i:i + BATCH], **kw).images
                c = int(args.res * 0.7)
                o = (args.res - c) // 2
                x = F.interpolate(im[:, :, o:o + c, o:o + c].float(), size=(64, 64), mode='bicubic', antialias=True).clamp(0, 1)
                px = (x * 255).round().byte()
                dec.append(oracle(px.float() / 127.5 - 1).cpu().numpy())
                if i == 0:
                    thumbs = px[:8].permute(0, 2, 3, 1).cpu().numpy()
            save[f'dec_{s}'] = np.concatenate(dec).astype(np.int8)
            save[f'thumb_{s}'] = thumbs
        np.savez_compressed(f, **save)
        print(arm, e['id'], flush=True)


if __name__ == '__main__':
    main()
