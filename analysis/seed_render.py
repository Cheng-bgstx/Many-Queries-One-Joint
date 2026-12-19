"""Render the new noise rows in seed_routes using the original complete prompt.

Use with one visible GPU per worker. Only compact decoded attribute values,
generator IDs and input-plan codes are persisted. Restart safe. Workers take
interleaved 500-position blocks. The original two-step renderer and
single-image VAE decoding are retained.
"""
import argparse
import logging
logging.getLogger('diffusers.models.modeling_utils').setLevel(logging.ERROR)
from pathlib import Path
import crossed_routes
import time
import numpy as np
import torch
from torch.nn.functional import interpolate

import paired
import pooled_render as base
import seed_routes as routes
from t2i.evaluate_t2i import load_t2i

DEVICE='cuda:0'
BATCH=25

def room(min_gib):
    while torch.cuda.mem_get_info()[0] < min_gib*1024**3:
        print('Waiting for free device memory',min_gib,flush=True)
        time.sleep(45)


def decode(pipe,reader,core,codes,key,offset=0):
    gen=torch.Generator(device=DEVICE).manual_seed(int(key))
    gen.set_offset(12*offset)
    x=routes.bits(codes,len(core.ATTRS))
    mask=np.ones(len(core.ATTRS),bool)
    out=[]
    for j in range(0,len(codes),BATCH):
        batch=x[j:j+BATCH]
        prompts=[core.prompt(v,mask,complete=True) for v in batch]
        prompts.extend([prompts[-1]]*(BATCH-len(prompts)))
        before=gen.get_offset()
        im=pipe(prompt=prompts,num_inference_steps=2,guidance_scale=0.,height=512,width=512,
                generator=gen,output_type='pt').images
        assert gen.get_offset()==before+12
        if core.NATURAL:
            pix=interpolate(im.float(),size=(224,224),mode='bicubic',antialias=True).clamp(0,1)
            z=reader((pix*255).round().byte().float()/255)
        else:
            c=int(512*.7)
            o=(512-c)//2
            pix=interpolate(im[:,:,o:o+c,o:o+c].float(),size=(64,64),mode='bicubic',antialias=True).clamp(0,1)
            z=reader((pix*255).round().byte().float()/127.5-1)
        out.append(z[:len(batch)].cpu().numpy())
    return routes.pack(np.vstack(out))


def verify(pipe,reader,core,bank):
    # Replay a selection from every archive noise panel using the same
    # generator, offset, prompt, and noise-batch position.
    count=0
    for r in range(routes.REPS):
        choices=bank[routes.PANEL[bank[:,1]//500]==r]
        sub=choices[len(choices)//2]
        slot=int(sub[1])
        b=slot//BATCH
        section=choices[choices[:,1]//BATCH==b]
        _,rows=np.unique(section[:,1],return_index=True)
        group=section[rows]
        loc=group[:,1]%BATCH
        codes=np.full(BATCH,sub[0],np.int32)
        codes[loc]=group[:,0]
        i,s=divmod(slot//500,3)
        key=int(np.random.default_rng([i,s,7]).integers(2**62))
        y=decode(pipe,reader,core,codes,key,(slot%500)//BATCH)
        np.testing.assert_array_equal(y[loc],group[:,2])
        count+=len(loc)
    return count


def path(out,d,r,b,extra):
    return out/('extra' if extra else 'render')/d/f'seed{r}_row{b:06d}.npz'


@torch.inference_mode()
def run(out,worker,workers,min_free,extra=False):
    tag='extra' if extra else 'routes'
    get_seed=crossed_routes.seed if extra else routes.seed
    start=time.monotonic()
    pipe=None
    n=0
    jobs=0
    for di,d in enumerate(paired.DOMAINS):
        work=[]
        with np.load(out/'panels'/f'{d}_{tag}.npz') as z:
            for r in range(routes.REPS):
                new=z[f'new{r}']
                for b in range(0,len(new),routes.BLOCK):
                    task=jobs
                    jobs+=1
                    if task%workers!=worker:continue
                    codes=new[b:b+routes.BLOCK]
                    dst=path(out,d,r,b,extra)
                    key=get_seed(di,r,b)
                    if dst.exists():
                        with np.load(dst) as f:
                            assert f['seed']==key and np.array_equal(codes,f['codes'])
                            assert f['decoded'].shape==codes.shape
                    else:work.append((r,b,codes,dst,key))
            bank=z['bank']
        if not work:continue
        if pipe is None:
            room(min_free)
            pipe=load_t2i('sdxl-turbo',DEVICE)
            assert pipe.vae.use_slicing
        core,display,_,_,_=base.setup(d)
        reader=display.load_oracle(DEVICE)
        checked=verify(pipe,reader,core,bank)
        print('Replayed',d,checked,'peak reserved GiB',torch.cuda.max_memory_reserved()/1024**3,flush=True)
        for j,(r,b,codes,dst,key) in enumerate(work):
            tick=time.monotonic()
            decoded=decode(pipe,reader,core,codes,key)
            base.store(dst,codes=codes,seed=key,decoded=decoded)
            n+=len(codes)
            print(d,r,b,j+1,'of',len(work),'rows',n,'current/s',round(len(codes)/(time.monotonic()-tick),2),
                  'elapsed',round(time.monotonic()-start,1),'peak reserved GiB',round(torch.cuda.max_memory_reserved()/1024**3,2),flush=True)
        del reader
        torch.cuda.empty_cache()
    while base.pending:
        time.sleep(5)
        base.flush()
    print('Finished worker',worker,'rows',n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--min-free',type=float,default=19)
    p.add_argument('--extra',action='store_true',help='Fill gaps for the five crossed refits.')
    a=p.parse_args()
    assert 0<=a.worker<a.workers
    run(a.out,a.worker,a.workers,a.min_free,a.extra)
