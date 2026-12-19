"""C7: a second, independent image reader. Re-render a CelebA subset with SDXL-Turbo using the exact seeds/batching of
render.py (so the images are the ones the CLIP oracle read), then let Qwen2.5-VL-7B answer the 16 attributes as JSON
(greedy). Saves VLM and CLIP decisions per edge -> results_v2/img_vlm_{arm}/edge{id}.npz (dec_{stream}, clip_{stream}).

Usage: V2_N=100 python vlm_oracle.py render ARM... | V2_N=100 python vlm_oracle.py read ARM...
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE
import torch
import torch.nn.functional as F

os.environ.setdefault('V2_N', '100')
import render as R  # noqa: E402
from core import ATTRS, POOL, RS  # noqa: E402
from llm_plan import parse  # noqa: E402

EDGES = R.EDGES[:32]
TMP = (WORKSPACE / 'raw/vlm_imgs')
VL = str(WORKSPACE / 'models/qwen2.5-vl-7b')
DESC = {'gender': 'is the person a man or a woman', 'young': 'does the person look young',
        'smiling': 'is the person smiling', 'eyeglasses': 'is the person wearing eyeglasses',
        'hat': 'is the person wearing a hat', 'lipstick': 'is the person wearing lipstick',
        'beard': 'does the person have a beard', 'heavy_makeup': 'is the person wearing heavy makeup',
        'mouth_open': 'is the mouth slightly open', 'blond_hair': 'does the person have blond hair',
        'black_hair': 'does the person have black hair', 'gray_hair': 'does the person have gray hair',
        'bangs': 'does the person have bangs', 'wavy_hair': 'does the person have wavy hair',
        'goatee': 'does the person have a goatee', 'sideburns': 'does the person have sideburns'}


def question():
    keys = [POOL[n][0] for n in ATTRS]
    lines = '\n'.join(f'- {k}: {DESC[k]}? ' + ('"man" or "woman"' if k == 'gender' else '"yes" or "no"') for k in keys)
    return ('Look at the photo and answer each question about the person.\n' + lines +
            '\nReply with only one JSON object with exactly these keys.')


@torch.no_grad()
def render(arms):
    dev = torch.device('cuda:0')
    pipe, oracle = R.load_t2i('sdxl-turbo', dev), R.load_oracle(dev)
    for arm in arms:
        z = np.load(RS/f'plans_{"oracle" if arm == "direct" else arm}.npz')
        (TMP/arm).mkdir(parents=True, exist_ok=True)
        ref = RS/f'img_sdxl-turbo_{arm}'
        for e in EDGES:
            f = TMP/arm/f'edge{e["id"]:03d}.npz'
            if f.exists():
                continue
            save = {}
            for si, s in enumerate(('coarse', 'mix1', 'mix2')):
                prompts = R.stream_prompts(arm, e, z, s)
                g = torch.Generator(device=dev).manual_seed(int(np.random.default_rng([e['id'], si, 7]).integers(2**62)))
                dec, full = [], []
                for i in range(0, R.N, 25):  # batch 25 as in the main renders: identical generator stream
                    im = pipe(prompt=prompts[i:i+25], num_inference_steps=2, guidance_scale=0.0, height=512, width=512,
                              generator=g, output_type='pt').images
                    c = int(512*.7); o = (512-c)//2
                    x = F.interpolate(im[:, :, o:o+c, o:o+c].float(), size=(64, 64), mode='bicubic', antialias=True).clamp(0, 1)
                    dec.append(oracle(((x*255).round().byte()).float()/127.5-1).cpu().numpy())
                    full.append((F.interpolate(im.float(), size=(336, 336), mode='bicubic', antialias=True).clamp(0, 1)*255)
                                .round().byte().permute(0, 2, 3, 1).cpu().numpy())
                save[f'clip_{s}'] = np.concatenate(dec).astype(np.int8)
                save[f'img_{s}'] = np.concatenate(full)
                old = np.load(ref/f'edge{e["id"]:03d}.npz')[f'dec_{s}'][:R.N]
                save[f'match_{s}'] = np.float32((old == save[f'clip_{s}']).mean())
            np.savez(f, **save)
            print(arm, e['id'], 'clip agreement with main render', [float(save[f'match_{s}']) for s in ('coarse', 'mix1', 'mix2')],
                  flush=True)


@torch.no_grad()
def read(arms, bs=48):
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(VL, min_pixels=336*336, max_pixels=336*336)
    proc.tokenizer.padding_side = 'left'
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(VL, torch_dtype=torch.bfloat16).to('cuda:0').eval()
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question()}]}]
    text = proc.apply_chat_template(msg, add_generation_prompt=True)
    stats = {'images': 0, 'unparsed': 0}
    for arm in arms:
        out = RS/f'img_vlm_{arm}'; out.mkdir(exist_ok=True)
        for e in EDGES:
            f = out/f'edge{e["id"]:03d}.npz'
            if f.exists():
                continue
            z = np.load(TMP/arm/f'edge{e["id"]:03d}.npz')
            save = {}
            for s in ('coarse', 'mix1', 'mix2'):
                imgs, dec = z[f'img_{s}'], []
                for i in range(0, len(imgs), bs):
                    batch = [Image.fromarray(x) for x in imgs[i:i+bs]]
                    inp = proc(text=[text]*len(batch), images=batch, return_tensors='pt', padding=True).to('cuda:0')
                    gen = model.generate(**inp, max_new_tokens=200, do_sample=False)
                    for t in proc.batch_decode(gen[:, inp['input_ids'].shape[1]:], skip_special_tokens=True):
                        r = parse(t); stats['images'] += 1
                        if r is None:  # unreadable answer: mark as missing
                            stats['unparsed'] += 1; r = [-1]*len(ATTRS)
                        dec.append(r)
                save[f'dec_{s}'] = np.array(dec, np.int8)
                save[f'clip_{s}'] = z[f'clip_{s}']
            np.savez(f, **save)
            print(arm, e['id'], stats, flush=True)
    (RS/'vlm_read_stats.json').write_text(json.dumps(stats))


if __name__ == '__main__':
    {'render': render, 'read': read}[sys.argv[1]](sys.argv[2:])
