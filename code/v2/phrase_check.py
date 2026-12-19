"""Realizer calibration: does SDXL-Turbo render each attribute phrase, as read by the oracle? (no test data involved)"""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from layout import CODE
sys.path.insert(0, str(CODE))
from core import ATTRS, RUNS  # noqa: E402
from render import load_oracle  # noqa: E402
from t2i.evaluate_t2i import load_t2i  # noqa: E402

CAND = json.loads(sys.argv[1])  # {attr: [phrase, ...]}
dev = torch.device('cuda:0'); pipe, oracle = load_t2i('sdxl-turbo', dev), load_oracle(dev)
out = {}
for attr, phrases in CAND.items():
    j = ATTRS.index(attr)
    for ph in phrases:
        rates = []
        for subj in ('young woman', 'young man', 'middle-aged woman', 'middle-aged man'):
            p = f'a head-and-shoulders portrait photo of a {subj}' + (f', {ph}' if ph else '') + ', centered, looking at the camera, plain background'
            g = torch.Generator(device=dev).manual_seed(0)
            im = pipe(prompt=[p]*25, num_inference_steps=2, guidance_scale=0., height=512, width=512, generator=g, output_type='pt').images
            c = int(512*.7); o = (512-c)//2
            x = F.interpolate(im[:, :, o:o+c, o:o+c].float(), size=(64, 64), mode='bicubic', antialias=True).clamp(0, 1)
            rates.append(float(oracle((x*255).round()/127.5-1)[:, j].float().mean()))
        out[f'{attr}|{ph}'] = rates
        print(attr, repr(ph), np.round(rates, 2).tolist(), flush=True)
(RUNS/'phrase_check').mkdir(exist_ok=True)
(RUNS/'phrase_check'/'result.json').write_text(json.dumps(out, indent=1))
