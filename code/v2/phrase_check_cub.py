"""Realizer calibration for bird phrases: oracle-read rate of each attribute with and without its phrase (no test data)."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from layout import CODE
sys.path.insert(0, str(CODE))
from core import ATTRS, DOMAIN, POOL, RUNS, SUBJECT  # noqa: E402
from render import load_oracle  # noqa: E402
from t2i.evaluate_t2i import load_t2i  # noqa: E402

dev = torch.device('cuda:0'); pipe, oracle = load_t2i('sdxl-turbo', dev), load_oracle(dev)
out = {}
CAND = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {n: ['', POOL[n][1]] for n in ATTRS}
for n, phs in CAND.items():
    j = ATTRS.index(n)
    for ph in phs:
        p = SUBJECT[DOMAIN][0] + (f', {ph}' if ph else '') + SUBJECT[DOMAIN][1]
        g = torch.Generator(device=dev).manual_seed(0)
        im = pipe(prompt=[p]*25, num_inference_steps=2, guidance_scale=0., height=512, width=512, generator=g, output_type='pt').images
        px = (F.interpolate(im.float(), size=(224, 224), mode='bicubic', antialias=True).clamp(0, 1)*255).round()
        out[f'{n}|{ph}'] = float(oracle(px/255)[:, j].float().mean())
        print(n, repr(ph), round(out[f'{n}|{ph}'], 2), flush=True)
(RUNS/'phrase_check.json').write_text(json.dumps(out, indent=1))
