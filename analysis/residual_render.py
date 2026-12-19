"""Render the center plans not covered by the two proposal draws.

Generate all three noise tensors for each original 25-row SDXL-Turbo batch
from the original seed and select the corresponding positions. Replay the
archived conditional proposals at those same positions as a check.
"""
import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import interpolate

import pooled_render as base

from paired import DOMAINS,LLMS
from couple import STREAMS,store
from diffusers.utils.torch_utils import randn_tensor
from diffusers.schedulers import scheduling_euler_ancestral_discrete as scheduler

B=25
DEVICE='cuda:0'
DTYPE=torch.float16


def noise_panels(positions):
    blocks=[]
    for i,s,j in positions:
        seed=int(np.random.default_rng([i,s,7]).integers(2**62))
        gen=torch.Generator(device=DEVICE).manual_seed(seed)
        gen.set_offset(int(j//B)*12)
        # Initial latents and each of the two ancestral updates.
        draws=[randn_tensor((B,4,64,64),generator=gen,device=torch.device(DEVICE),dtype=DTYPE)[int(j%B)]
               for _ in range(3)]
        assert gen.get_offset()==(int(j//B)+1)*12
        blocks.append(torch.stack(draws))
    return torch.stack(blocks,dim=1)


def render(pipe,core,oracle,plans,panels):
    prompts=[core.prompt(v,np.ones(len(v),bool),complete=True) for v in plans]
    # Patch only the draw function of the local Euler ancestral scheduler
    # for this call. The scheduler and denoiser are otherwise unchanged.
    index=iter(panels[1:])
    def draw(shape,generator,device,dtype):
        noise=next(index)
        assert noise.shape==shape and noise.dtype==dtype and device==noise.device
        return noise.clone()
    with patch.object(scheduler,'randn_tensor',draw):
        im=pipe(prompt=prompts,latents=panels[0].clone(),num_inference_steps=2,
                guidance_scale=0.,height=512,width=512,output_type='pt').images
    assert next(index,None) is None
    if core.NATURAL:
        px=interpolate(im.float(),size=(224,224),mode='bicubic',antialias=True).clamp(0,1)
        pred=oracle((px*255).round().byte().float()/255)
    else:
        c=int(512*.7)
        o=(512-c)//2
        px=interpolate(im[:,:,o:o+c,o:o+c].float(),size=(64,64),mode='bicubic',antialias=True).clamp(0,1)
        pred=oracle((px*255).round().byte().float()/127.5-1)
    return pred.cpu().numpy().astype(np.uint8)


@torch.inference_mode()
def generate(out):
    from t2i.evaluate_t2i import load_t2i
    pipe=load_t2i('sdxl-turbo',DEVICE)
    assert type(pipe.scheduler)==scheduler.EulerAncestralDiscreteScheduler
    t0=time.monotonic()
    n=0
    bits=0
    for d in DOMAINS:
        core,display,_,_,edges=base.setup(d)
        oracle=display.load_oracle(DEVICE)
        for m in LLMS:
            folder=out/'center_images'/d/m
            target=folder/'residual_decoded.npz'
            with np.load(folder/'residual.npz') as z:
                positions,plans,check=(z[k] for k in ('positions','plans','check'))
            if target.exists():
                with np.load(target) as z:
                    assert np.array_equal(z['positions'],positions) and np.array_equal(z['plans'],plans)
                    assert z['checked']==check.size and z['decoded'].shape==plans.shape
                bits+=check.size
                n+=len(positions)
                continue
            # The original targets are checked for every residual position.
            ref=np.empty_like(check)
            for i in np.unique(positions[:,0]):
                with np.load(core.RS/f'img_sdxl-turbo_{m}_dist'/f'edge{i:03d}.npz') as z:
                    views=np.stack([z[f'dec_{s}'] for s in STREAMS])
                take=positions[:,0]==i
                ref[take]=views[positions[take,1],positions[take,2]]
            decoded=np.empty_like(plans)
            for start in range(0,len(positions),B):
                # Keep original batch width even for the final panel.
                row=np.arange(start,min(start+B,len(positions)))
                batch=np.resize(row,B)
                noise=noise_panels(positions[batch])
                repeated=render(pipe,core,oracle,check[batch],noise)
                np.testing.assert_array_equal(repeated[:len(row)],ref[row])
                decoded[row]=render(pipe,core,oracle,plans[batch],noise)[:len(row)]
            assert np.isin(decoded,[0,1]).all()
            store(target,positions=positions,plans=plans,checked=check.size,decoded=decoded)
            bits+=check.size
            n+=len(positions)
            print(d,m,'positions',len(positions),'verified bits',bits,'elapsed',round(time.monotonic()-t0,1),flush=True)
        del oracle
        torch.cuda.empty_cache()
    print('Completed',n,'positions with',bits,'matched bits',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--root',type=Path,required=True)
    args=cli.parse_args()
    os.environ['MQJ_ROOT']=str(args.root.resolve())
    generate(args.out)
