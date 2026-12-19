"""Extend the original pooled runs to full size, checking noise alignment.

Use after pooled_render.py --n 25, or use that program directly with --n 250.
Both routes retain the identical prefixes. Only new draws need to be decoded.
Select disjoint subsequences with --workers and --worker.
"""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
import pooled_render as base
from t2i.evaluate_t2i import load_t2i

B=base.BATCH
N=250

@torch.inference_mode()
def draw(pipe,reader,core,x,i,stream,start=0,stride=None):
    seed=int(np.random.default_rng([i,stream,7]).integers(2**62))
    rng=torch.Generator(device='cuda:0').manual_seed(seed)
    assert len(x)%B==start%B==0
    if start:
        assert stride is not None
        rng.set_offset(stride*(start//B))
    answers=[]
    for ofs in range(0,len(x),B):
        prompts=[core.prompt(v,np.ones(len(v),bool),complete=True) for v in x[ofs:ofs+B]]
        before=rng.get_offset()
        images=pipe(prompt=prompts,num_inference_steps=2,guidance_scale=0.,height=512,width=512,
                    generator=rng,output_type='pt').images
        consumed=rng.get_offset()-before
        if stride is None:stride=consumed
        assert stride>0 and stride==consumed
        px=(torch.nn.functional.interpolate(images.float(),size=(224,224),mode='bicubic',
             antialias=True).clamp(0,1)*255).round().byte()
        answers.append(reader(px.float()/255.).cpu().numpy().astype(np.uint8))
    return np.vstack(answers),stride


def run(out,worker,workers):
    start=time.monotonic()
    pipe=None
    count=0
    for d,m in base.TASKS:
        model=base.LLMS[m]
        folder=out/d/model
        core,render,_,_,edges=base.setup(d)
        q=core.MixtureJoint.load(folder/'pooled_fit.npz')
        take=[]
        for edge in edges:
            i=edge['id']
            if count%workers==worker:
                path=folder/f'edge{i:03d}.npz'
                with np.load(path) as t:
                    n=t['decoded'].shape[1]
                    assert n in (B,N)
                if n<N:take.append(edge)
            count+=1
        if not take:continue
        if pipe is None:pipe=load_t2i('sdxl-turbo','cuda:0')
        reader=render.load_oracle('cuda:0')
        with np.load(core.RS/f'plans_{model}_dist.npz') as z:
            # Verify the offset jump at both ends of each worker's first parent stream.
            i=take[0]['id']
            hist=z[f'e{i}_coarse']
            first,stride=draw(pipe,reader,core,hist[:B],i,0)
            last,_=draw(pipe,reader,core,hist[N-B:N],i,0,N-B,stride)
            with np.load(core.RS/f'img_sdxl-turbo_{model}_dist'/f'edge{i:03d}.npz') as y:
                original=y['dec_coarse']
                np.testing.assert_array_equal(first,original[:B])
                np.testing.assert_array_equal(last,original[N-B:N])
            print('Aligned',d,model,i,'stride',stride,'matched',first.size+last.size,'bits',flush=True)
            for j,edge in enumerate(take):
                i=edge['id']
                path=folder/f'edge{i:03d}.npz'
                plans,branches=base.streams(q,model,core,edge)
                plans=np.stack(plans).astype(np.uint8)
                branches=np.stack(branches)
                for b,v in enumerate(branches):np.testing.assert_array_equal(v,z[f'e{i}_rv{b+1}'])
                with np.load(path) as f:
                    np.testing.assert_array_equal(f['plans'],plans[:,:B])
                    np.testing.assert_array_equal(f['branches'],branches[:,:B])
                    prefix=f['decoded']
                assert prefix.shape==(3,B,len(core.ATTRS))
                suffix=np.stack([draw(pipe,reader,core,x[B:],i,k,B,stride)[0] for k,x in enumerate(plans)])
                decoded=np.concatenate([prefix,suffix],axis=1)
                assert plans.shape==decoded.shape==(3,N,len(core.ATTRS))
                assert not (decoded>1).any()
                base.store(path,plans=plans,decoded=decoded,branches=branches)
                print(d,model,i,j+1,'of',len(take),'elapsed',round(time.monotonic()-start,1),flush=True)
        del reader
        torch.cuda.empty_cache()
    assert count==435
    while base.pending:
        print('Rechecking pending writes',len(base.pending),flush=True)
        time.sleep(5)
        base.flush()
    print('All requested streams saved',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    assert 0<=a.worker<a.workers
    run(a.out,a.worker,a.workers)
