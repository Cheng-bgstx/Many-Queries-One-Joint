"""Construct three noise-disjoint rendering panels for the frozen plan streams.

The unit of simulation is a full four-domain panel. Inputs include the
original decoded banks, the pooled controls and the center plans. Matching
uses only plans, generator IDs and offsets. The first 25 positions per
stream require fresh GPU noise for every panel. No plan is resampled.
"""
import argparse
import io
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import paired
from compromise import write
from crossrender import S, check_plans

N=250
PREFIX=25
BASE=2026121207
REPS=3
ARM=('expansion','conditional','center','pooled')
PROTOCOL=Path(__file__).resolve().parents[1]/'code'/'protocol'
# The entire original generator (not a random subset of its images)
# belongs to one panel. Its ID was reused across domains and planners.
PANEL=np.random.default_rng(BASE).permutation(64*3)%REPS


def put(path, **arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    b=io.BytesIO()
    np.savez_compressed(b,**arrays)
    write(path,b.getvalue())


def bits(x,k):
    return ((x[...,None]>>np.arange(k))&1).astype(np.uint8)


def pack(x):
    assert np.isin(x,[0,1]).all()
    return (x@(1<<np.arange(x.shape[-1]))).astype(np.int32)


def load(root,prior,d):
    """Register only the fixed complete-plan prompt and the two-step SDXL channel."""
    edges,_,keep,_=paired.protocol(PROTOCOL/d)
    ids=np.flatnonzero(keep)
    k=len(paired.read(PROTOCOL/d/'attrs_selected.json'))
    original=root/'repro'/('results_v2' if d=='celeba' else 'results_v2_'+d)
    assert paired.read(original/'edges_test.json')==edges
    x=np.full((len(ids),3,4,3,N),-1,dtype=np.int32)
    table=[]
    def register(i,p,y):
        # Exactly one observation per (plan,noise) key is retained below.
        assert p.shape==y.shape and p.shape[0]==3 and p.shape[2]==k
        n=p.shape[1]
        assert n in (250,500)
        u=(3*i+np.arange(3)[:,None])*500+np.arange(n)
        table.append(np.stack([pack(p),u,pack(y)],axis=-1).reshape(-1,3))
    sources=['oracle','pcd_data','llama3.1-8b_upsample_expand','llama3.1-8b_upsample_dist']
    for m in paired.LLMS:
        sources.extend([m+'_expand',m+'_dist'])
        if d=='celeba':sources.append(m+'-pooled_dist')
    if d=='celeba':
        sources+=['anyorder_dist','anyorder_pq','qwen2.5-3b_upsample_dist','qwen2.5-3b_upsample_expand',
                  'oracle-ours_dist','oracle-pooled_dist','qwen3-14b_dist','qwen3-14b_expand']
    for name in sources:
        with np.load(original/f'plans_{name}.npz') as z:
            for i in range(64):
                p=np.stack([z[f'e{i}_{s}'] for s in S])
                with np.load(original/f'img_sdxl-turbo_{name}'/f'edge{i:03d}.npz') as b:
                    y=np.stack([b['dec_'+s] for s in S])
                register(i,p,y)
                if keep[i]:
                    j=np.searchsorted(ids,i)
                    for mi,m in enumerate(paired.LLMS):
                        for ai,tag in [(0,'_expand'),(1,'_dist'),(3,'-pooled_dist')]:
                            if name==m+tag:
                                x[j,mi,ai]=pack(p[:,:N])
    for j,i in enumerate(ids):
        for mi,m in enumerate(paired.LLMS):
            if d!='celeba':
                with np.load(prior/'pooled_images'/d/m/f'edge{i:03d}.npz') as z:
                    register(i,z['plans'],z['decoded'])
                    x[j,mi,3]=pack(z['plans'])
            with np.load(prior/'center_images'/d/m/f'edge{i:03d}.npz') as z:
                x[j,mi,2]=pack(z['plans'])
                assert np.all(x[j,mi]>=0)
                for a in x[j,mi]:
                    check_plans(bits(a,k),z['branches'],edges[i])
    bank=np.concatenate(table)
    key=bank[:,0].astype(np.int64)*100000+bank[:,1]
    ix=np.argsort(key,kind='stable')
    same=np.diff(key[ix])==0
    # Duplicate keys never select an output based on its value.
    errors=int((np.diff(bank[ix,2])[same]!=0).sum())
    print(d,'overlap checks',same.sum(),'differences',errors,flush=True)
    if errors:
        raise ValueError('Disagreeing decoded attributes for identical prompts and noise')
    return k,ids,x,bank[ix[np.r_[True,~same]]]


def assign(x,bank,k,r,di):
    """Negative routes require fresh noise. Nonnegative routes index bank rows."""
    rng=np.random.default_rng([BASE,1,r,di])
    allowed=np.flatnonzero(PANEL[bank[:,1]//500]==r)
    choices=[[] for _ in range(2**k)]
    for row in rng.permutation(allowed):
        choices[bank[row,0]].append(int(row))
    plans=[]
    fresh=[[] for _ in range(2**k)]
    routed=np.empty_like(x)
    # In each case and arm, assign distinct rows across ALL three streams.
    # After the fresh prefix, process plans with fewer archive options first.
    positions=np.arange(3*N)
    first=positions[positions%N<PREFIX]
    rest=positions[positions%N>=PREFIX]
    size=np.array(list(map(len,choices)))
    for values,links in zip(x.reshape(-1,3*N),routed.reshape(-1,3*N)):
        pending=np.r_[first,rest[np.argsort(size[values[rest]],kind='stable')]]
        taken=set()
        af={}
        ah={}
        for pos in pending:
            v=int(values[pos])
            if pos%N>=PREFIX:
                seq=choices[v]
                cursor=ah.get(v,0)
                while cursor<len(seq) and int(bank[seq[cursor],1]) in taken:
                    cursor+=1
                ah[v]=cursor+1
                if cursor<len(seq):
                    loc=seq[cursor]
                    links[pos]=loc
                    taken.add(int(bank[loc,1]))
                    continue
            cursor=af.get(v,0)
            if cursor==len(fresh[v]):
                plans.append(v)
                fresh[v].append(-len(plans))
            links[pos]=fresh[v][cursor]
            af[v]=cursor+1
    return routed,np.array(plans,dtype=np.int32)


def validate(x,bank,route,new,r):
    old=route>=0
    assert not old[...,:PREFIX].any()
    assert np.array_equal(x[old],bank[route[old],0])
    assert np.array_equal(x[~old],new[-route[~old]-1])
    assert np.array_equal(np.unique(-route[~old]-1),np.arange(len(new)))
    noise=route.copy()
    noise[old]=bank[route[old],1]
    assert np.all(PANEL[noise[old]//500]==r)
    assert np.all(np.diff(np.sort(noise.reshape(-1,3*N),axis=1),axis=1)>0)
    return np.count_nonzero(old)


def prepare(root, prior, out, d):
    di=paired.DOMAINS.index(d)
    k,ids,x,bank=load(root,prior,d)
    obj=dict(ids=ids,x=x,k=k)
    used=[]
    for r in range(REPS):
        links,new=assign(x,bank,k,r,di)
        count=validate(x,bank,links,new,r)
        print(d,r,'fresh unique',len(new),'fresh positions',x.size-count,'bank positions',count,flush=True)
        obj[f'route{r}']=links
        obj[f'new{r}']=new
        used.append(np.unique(links[links>=0]))
    selected=np.unique(np.concatenate(used))
    for r in range(REPS):
        route=obj[f'route{r}']
        route[route>=0]=np.searchsorted(selected,route[route>=0])
        validate(x,bank[selected],route,obj[f'new{r}'],r)
    put(out/'panels'/f'{d}_routes.npz',bank=bank[selected],**obj)


def seed(di,r,block):
    # Unique per domain, panel, fresh block. No sharing of old generator IDs.
    return int(np.random.default_rng([BASE,2,di,r,block]).integers(2**62))


def merge(out):
    seeds={int(np.random.default_rng([i,s,7]).integers(2**62)) for i in range(64) for s in range(3)}
    assert len(seeds)==192
    for di,d in enumerate(paired.DOMAINS):
        with np.load(out/'panels'/f'{d}_routes.npz') as z:
            y=[]
            for r in range(REPS):
                x,bank,route,new=[z[t] for t in ('x','bank',f'route{r}',f'new{r}')]
                old=route>=0
                validate(x,bank,route,new,r)
                imgs=np.empty(len(new),dtype=np.int32)
                for b in range(0,len(new),BLOCK):
                    with np.load(out/'render'/d/f'seed{r}_row{b:06d}.npz') as f:
                        n=min(len(new)-b,BLOCK)
                        sid=seed(di,r,b)
                        assert sid not in seeds and f['seed']==sid
                        seeds.add(sid)
                        assert np.array_equal(f['codes'],new[b:b+n])
                        imgs[b:b+n]=f['decoded']
                v=np.empty_like(x)
                v[old]=bank[route[old],2]
                v[~old]=imgs[-route[~old]-1]
                y.append(bits(v,int(z['k'])))
            put(out/'panels'/f'{d}.npz',ids=z['ids'],decoded=np.stack(y))
    print('Generator IDs checked for collisions:',len(seeds))

BLOCK=500
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prior',type=Path)
    p.add_argument('--root',type=Path)
    p.add_argument('--merge',action='store_true')
    p.add_argument('--domain',choices=paired.DOMAINS)
    a=p.parse_args()
    if a.merge: merge(a.out)
    else:
        for d in ([a.domain] if a.domain else paired.DOMAINS):
            prepare(a.root,a.prior,a.out,d)
