"""Rebuild pooled image controls on CUB, SUN and AwA2 from the original fitting pools.

Set MQJ_ROOT to the experiment root. Run once per worker with a dedicated visible GPU.
The original one-fit GPU recipe is retained, distinct from refit.py's paired CPU runs.
"""
from pathlib import Path
import argparse, sys, json, os, io, time, zlib, importlib
import numpy as np
import torch
import torch.nn.functional as F
from paired import LLMS, protocol
from channel import save

code=Path(__file__).resolve().parents[1]/'code'
sys.path[:0]=[str(code/'v2'),str(code)]
BATCH=25
STREAMS=('coarse','mix1','mix2')
# Fixed partitions. The heavy 1024-component runs alternate between GPUs.
TASKS=[('cub',0),('sun',0),('awa2',1),('cub',1),('sun',2),('awa2',0),('cub',2),('sun',1),('awa2',2)]


# Buffer only pending writes in memory on a transient CPFS quota error.
pending={}
def flush():
    for path,payload in list(pending.items()):
        try:
            path.parent.mkdir(exist_ok=True,parents=True)
            save(path,payload)
        except OSError as exc:
            if exc.errno!=28: raise
            return
        del pending[path]


def store(path, **arrays):
    buf=io.BytesIO()
    np.savez_compressed(buf,**arrays)
    pending[path]=buf.getvalue()
    flush()
    if len(pending) in (1,25,50,100,200):print('waiting for storage',len(pending),flush=True)


def setup(d):
    os.environ['V2_DOMAIN']=d
    import core, render, distill, joints
    for lib in [core,joints,distill,render]:
        importlib.reload(lib)
    edges,_,keep,_=protocol(code/'protocol'/d)
    assert render.EDGES==edges and core.DOMAIN==d
    return core, render, distill, joints, [e for e in edges if keep[e['id']]]


def fit(d,model,folder,core,distill,joints,check=False):
    cap=json.loads((code/'protocol'/d/'capacity.json').read_text())['selected_C']
    desc=json.loads((core.RUNS/f'mixture_{model}_distilled.json').read_text())
    assert desc['C']==cap
    path=folder/'pooled_fit.npz'
    if path.is_file() and not check:
        return core.MixtureJoint.load(path)
    reqs=distill.val_requests()
    with np.load(core.RS/f'llm_plans_{model}_validation.npz') as z:
        assert set(reqs)==set(z.files)
        samples=[(ev,z[k].astype(np.int64)) for k,ev in reqs.items()]
    assert desc['samples']==len(samples)*25==25*desc['requests']
    assert all(len(x)==25 and np.all(x[:,list(e)]==list(e.values())) for e,x in samples)
    if check:
        rec,loss=joints.distill_mixture(samples,C=cap)
        orig=core.MixtureJoint.load(core.RUNS/f'mixture_{model}_distilled.npz')
        for a in ['log_pi','logit_t']:
            np.testing.assert_allclose(getattr(orig,a),getattr(rec,a),atol=1e-7,rtol=0)
        print('matched conditional fit verified',d,model,loss,flush=True)
        return
    # Both objectives call the same GPU routine. The generator, request order,
    # sample weights, initialization, batch size and step count are identical.
    start=time.monotonic()
    q,loss=joints.distill_mixture([({},x) for _,x in samples],C=cap)
    store(path,log_pi=q.log_pi,logit_t=q.logit_t,loss=loss,seed=0,steps=4000,capacity=cap)
    print('pooled fit',d,model,loss,round(time.monotonic()-start,1),'seconds',flush=True)
    return q


def streams(q,model,core,e):
    # Preserve the original sampling schedule, then retain a common prefix.
    i=e['id']
    shared=np.random.default_rng([i,99])
    rng=np.random.default_rng([i,zlib.crc32((model+'-pooled_dist').encode())%997])
    plans=[q(core.ev_of(e),250,rng)]
    rv=[]
    for s in (1,2):
        branch=shared.random(250)<e['q_r1']
        x=np.zeros_like(plans[0])
        for v in (0,1):
            idx=np.where(branch==v)[0]
            if len(idx): x[idx]=q(core.ev_of(e,v),len(idx),rng)
        plans.append(x)
        rv.append(branch)
    return plans,rv


@torch.inference_mode()
def generate(pipe,oracle,core,x,index,si):
    rng=torch.Generator(device='cuda:0').manual_seed(int(np.random.default_rng([index,si,7]).integers(2**62)))
    assert len(x)%BATCH==0
    outputs=[]
    for start in range(0,len(x),BATCH):
        prompts=[core.prompt(v,np.ones(len(v),bool),complete=True) for v in x[start:start+BATCH]]
        im=pipe(prompt=prompts,num_inference_steps=2,guidance_scale=0.,height=512,width=512,
                generator=rng,output_type='pt').images
        px=(F.interpolate(im.float(),size=(224,224),mode='bicubic',antialias=True).clamp(0,1)*255).round().byte()
        outputs.append(oracle(px.float()/255.).cpu().numpy().astype(np.uint8))
    return np.vstack(outputs)


def run(args):
    pipe=None
    from t2i.evaluate_t2i import load_t2i
    start=time.monotonic()
    for task,(d,m) in enumerate(TASKS):
        if task%args.workers!=args.worker:continue
        model=LLMS[m]
        folder=args.out/d/model

        core,render,distill,joints,edges=setup(d)
        if args.check_fits:
            fit(d,model,folder,core,distill,joints,True)
            continue
        q=fit(d,model,folder,core,distill,joints)
        torch.cuda.empty_cache()
        if args.fit_only:continue
        if pipe is None:
            pipe=load_t2i('sdxl-turbo','cuda:0')
        oracle=render.load_oracle('cuda:0')
        with np.load(core.RS/f'plans_{model}_dist.npz') as z:
            i=edges[0]['id']
            repeat=generate(pipe,oracle,core,z[f'e{i}_coarse'][:BATCH],i,0)
            with np.load(core.RS/f'img_sdxl-turbo_{model}_dist'/f'edge{i:03d}.npz') as y:
                mismatches=(repeat!=y['dec_coarse'][:BATCH]).sum()
                print('replay',d,model,'bit differences',mismatches,'of',repeat.size,flush=True)
                if mismatches>0.01*repeat.size: raise ValueError('Check the renderer before extending the benchmark.')
            store(folder/'replay.npz',decoded=repeat,edge=i)
            for j,e in enumerate(edges):
                i=e['id']
                path=folder/f'edge{i:03d}.npz'
                if path.exists():
                    with np.load(path) as f:
                        if f['decoded'].shape==(3,args.n,len(core.ATTRS)):continue
                plans,rv=streams(q,model,core,e)
                for b,v in enumerate(rv):np.testing.assert_array_equal(v,z[f'e{i}_rv{b+1}'])
                plans=np.asarray(plans,dtype=np.uint8)[:,:args.n]
                decoded=np.stack([generate(pipe,oracle,core,x,i,s) for s,x in enumerate(plans)])
                store(path,plans=plans,decoded=decoded,branches=np.stack(rv)[:,:args.n])
                if j%10==0 or j+1==len(edges):
                    print(d,model,j+1,len(edges),'elapsed',round(time.monotonic()-start,1),flush=True)
        del oracle


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--n',type=int,default=BATCH)
    p.add_argument('--check-fits',action='store_true')
    p.add_argument('--fit-only',action='store_true')
    args=p.parse_args()
    assert 0<=args.worker<args.workers and args.n in range(25,251,25)
    run(args)
    while pending:
        print("Waiting to flush",len(pending),flush=True)
        time.sleep(10)
        flush()
    print('All records saved',flush=True)
