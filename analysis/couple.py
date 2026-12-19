"""Matched rendering of the compatible center from two proposal streams.

Draw choices use plans and independent uniforms only. No reader output, label,
or image enters a choice. Generate residual plans separately. The conditional
and pooled proposals share renderer seeds but have separate plan seeds.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
from pathlib import Path
import zlib
import os
import numpy as np
import radius
import paired
from compromise import write, indices
from trees import states,key

N=250
STREAMS=('coarse','mix1','mix2')
PROTOCOL=radius.line.PROTOCOL
SEED=0x615F106335C7


def stored_joint(path,grid):
    with np.load(path) as z:
        w=z['logit_t'].astype(float)
        pi=z['log_pi'].astype(float)
    bias=pi-np.logaddexp(0.,w).sum(1)
    mass=np.concatenate([np.exp(block@w.T+bias).sum(1) for block in np.array_split(grid,len(grid)//1024)])
    assert mass.min()>0 and abs(mass.sum()-1.)<1.e-5
    return mass/mass.sum(),pi,w


def sample(pi,w,request,n,rng):
    lp=pi.copy()
    for j,v in request:
        lp-=np.logaddexp(0.,w[:,j]*(1-2*v))
    c=rng.choice(len(lp),n,p=np.exp(lp-np.logaddexp.reduce(lp)))
    x=(rng.random((n,w.shape[1]))<1./(1.+np.exp(-w[c]))).astype(np.uint8)
    for j,v in request:
        x[:,j]=v
    return x


def proposal(params,edge,d,m,pooled):
    size=500 if d=='celeba' else N
    suffix='-pooled_dist' if pooled else '_dist'
    seed=zlib.crc32((m+suffix).encode())%997
    i=edge['id']
    rng=np.random.default_rng([i,seed])
    shared=np.random.default_rng([i,99])
    req=key(edge['coarse'])
    x=sample(*params,req,size,rng)
    plans=[x]
    branches=[]
    for _ in range(2):
        b=shared.random(size)<edge['q_r1']
        y=np.empty_like(x)
        for v in (0,1):
            take=np.flatnonzero(b==v)
            if len(take):
                y[take]=sample(*params,req+((edge['refinement_factor'],v),),len(take),rng)
        plans.append(y)
        branches.append(b)
    return np.array(plans)[:,:N],np.array(branches)[:,:N],seed


def strategy(p,q,t):
    # The excess demand is nonincreasing, waste of q is nondecreasing.
    # At the crossing the first plan is selected with probability 1-b.
    lo,hi=0.,1.
    for _ in range(48):
        b=(lo+hi)/2.
        if np.maximum(t-p-b*q,0.).sum()>np.maximum(b*q-t,0.).sum():
            lo=b
        else:
            hi=b
    b=(lo+hi)/2.
    first=np.minimum(p,np.maximum(t-b*q,0.))
    second=np.minimum(b*q,t-first)
    rest=np.maximum(t-first-second,0.)
    assert abs(1.-first.sum()-b)<1.e-12
    assert np.abs(first+second+rest-t).sum()<1.e-13
    return rest.sum(),first/p,second/(b*q),rest



def check_strategy():
    """Check analytic selection masses, including identical proposals and ties."""
    rng=np.random.default_rng(SEED)
    worst=0.
    for d in [2,3,7,32,256]:
        uniform=np.full(d,1./d)
        cases=[(uniform,uniform,uniform)]
        for _ in range(5):
            a,b,t=rng.dirichlet(np.ones(d),size=3)
            cases.extend([(a,b,t),(a,b,a),(a,b,b)])
        for p,q,t in cases:
            r,u,v,rest=strategy(p,q,t)
            reject=1.-p@u
            assert u.min()>=0 and u.max()<=1. and v.min()>=0 and v.max()<=1.
            err=abs(p*u+reject*q*v+rest-t).sum()
            assert abs(reject*(1.-q@v)-r)<1.e-12
            # At every trial b, one of the two lower bounds must exceed r.
            for b in np.linspace(0.,1.,101):
                assert max(np.maximum(t-p-b*q,0.).sum(),np.maximum(b*q-t,0.).sum())+1.e-12>=r
            worst=max(worst,err)
    assert worst<1.e-12
    return worst


def draw(p,q,t,x,y,rng):
    a,b=strategy(p,q,t),strategy(q,p,t)
    rev=b[0]<a[0]
    (err,first,second,rest),u,v=(b,y,x) if rev else (a,x,y)
    start=rng.random(len(u))<first[u]
    other=(~start)&(rng.random(len(v))<second[v])
    fresh=~(start|other)
    choices=np.where(start,int(rev),np.where(other,int(not rev),2))
    values=np.where(start,u,v)
    if fresh.any():
        values[fresh]=rng.choice(len(t),fresh.sum(),p=rest/err)
    return values,choices,err


def load_task(root,out,d,m):
    edges,val,keep,_=paired.protocol(PROTOCOL/d)
    paths='v2' if d=='celeba' else 'v2_'+d
    runs=root/'repro'/('runs_'+paths)
    src=root/'repro'/('results_'+paths)
    k=len(paired.read(PROTOCOL/d/'attrs_selected.json'))
    grid=states(k)
    pf=runs/f'mixture_{m}-pooled_distilled.npz' if d=='celeba' else out/'pooled_images'/d/m/'pooled_fit.npz'
    a,*ac=stored_joint(runs/f'mixture_{m}_distilled.npz',grid)
    b,*bc=stored_joint(pf,grid)
    problem=radius.Workload(k,sorted(val))
    t,cert=problem.solve(a,b)
    return [e for e in edges if keep[e['id']]],src,grid,ac,bc,a,b,t,cert


def couple(e,grid,ac,bc,a,b,t,d,m):
    i=e['id']
    x,rv,sa=proposal(ac,e,d,m,False)
    y,rv2,sb=proposal(bc,e,d,m,True)
    assert len({99,sa,sb})==3 and np.array_equal(rv,rv2)
    picks=np.full((3,N),-1)
    out=np.empty_like(x)
    probs=np.zeros((3,N))
    k=grid.shape[1]
    codes=np.arange(len(grid))
    rnd=np.random.default_rng([SEED,paired.DOMAINS.index(d),paired.LLMS.index(m),i])
    for s in range(3):
        for v in range(2 if s else 1):
            take=np.flatnonzero(rv[s-1]==v) if s else np.arange(N)
            if not len(take):
                continue
            req=key(e['coarse'])+(((e['refinement_factor'],v),) if s else ())
            idx=indices(codes,req)
            laws=[law[idx]/law[idx].sum() for law in (a,b,t)]
            u,w=[np.searchsorted(idx,z[s,take]@(1<<np.arange(k))) for z in (x,y)]
            assert np.array_equal(grid[idx[u]],x[s,take]) and np.array_equal(grid[idx[w]],y[s,take])
            local,choices,err=draw(*laws,u,w,rnd)
            picks[s,take]=choices
            out[s,take]=grid[idx[local]]
            probs[s,take]=err
    assert np.min(picks)>=0
    assert np.array_equal(out[picks==0],x[picks==0]) and np.array_equal(out[picks==1],y[picks==1])
    return out,rv,picks.astype(np.uint8),probs,x,y



def process(job):
    """Generate plans before any images are read. At scoring, replay all
    choices and check both proposal streams against their archived plans.
    """
    root,out,d,m,merge=job
    edges,src,grid,ac,bc,a,b,t,cert=load_task(root,out,d,m)
    folder=out/'center_images'/d/m
    folder.mkdir(exist_ok=True,parents=True)
    old=d=='celeba'
    residual=[]
    selections=np.zeros(3,int)
    expected=0.
    if merge:
        replies=np.load(folder/'residual_decoded.npz')
        residual_rows={tuple(pos):u for pos,u in zip(replies['positions'],replies['decoded'])}
        assert len(residual_rows)==len(replies['positions'])
        if old:
            pp=np.load(src/f'plans_{m}-pooled_dist.npz')
    with np.load(src/f'plans_{m}_dist.npz') as cp:
        for e in edges:
            i=e['id']
            name=f'edge{i:03d}.npz'
            plans,rv,picks,probs,x,y=couple(e,grid,ac,bc,a,b,t,d,m)
            np.testing.assert_array_equal(x,np.stack([cp[f'e{i}_{s}'][:N] for s in STREAMS]))
            np.testing.assert_array_equal(rv,np.stack([cp[f'e{i}_rv{j}'][:N] for j in (1,2)]))
            selections+=np.bincount(picks.ravel(),minlength=3)
            expected+=probs.sum()
            for s,j in zip(*np.nonzero(picks==2)):
                residual.append(([i,s,j],plans[s,j],x[s,j]))
            if not merge:
                continue
            with np.load(src/f'img_sdxl-turbo_{m}_dist'/name) as z:
                decoded=np.stack([z[f'dec_{s}'][:N] for s in STREAMS]).astype(np.uint8)
            if old:
                np.testing.assert_array_equal(y,np.stack([pp[f'e{i}_{s}'][:N] for s in STREAMS]))
                np.testing.assert_array_equal(rv,np.stack([pp[f'e{i}_rv{j}'][:N] for j in (1,2)]))
                with np.load(src/f'img_sdxl-turbo_{m}-pooled_dist'/name) as z:
                    pooled=np.stack([z[f'dec_{s}'][:N] for s in STREAMS]).astype(np.uint8)
            else:
                with np.load(out/'pooled_images'/d/m/name) as z:
                    np.testing.assert_array_equal(z['plans'],y)
                    np.testing.assert_array_equal(z['branches'],rv)
                    pooled=z['decoded']
            decoded[picks==1]=pooled[picks==1]
            for s,j in zip(*np.nonzero(picks==2)):
                decoded[s,j]=residual_rows.pop((i,s,j))
            assert decoded.shape==plans.shape and np.isin(decoded,[0,1]).all()
            store(folder/name,plans=plans,branches=rv,decoded=decoded,picks=picks)
    pos,plan,proposal_x=(np.array(z) for z in zip(*residual))
    if merge:
        assert not residual_rows
        np.testing.assert_array_equal(pos,replies['positions'])
        np.testing.assert_array_equal(plan,replies['plans'])
        replies.close()
        if old:
            pp.close()
    else:
        store(folder/'residual.npz',positions=pos,plans=plan,check=proposal_x,counts=selections,
              expected=expected,weight=cert['weight'],bound=abs(cert['from_a']-cert['from_b'])+max(0.,cert['kl']))
    print(d,m,selections,'expected',round(expected,2),'bound',cert['kl']+abs(cert['from_a']-cert['from_b']),flush=True)
    return selections


def store(path,**arrays):
    stream=io.BytesIO()
    np.savez_compressed(stream,**arrays)
    write(path,stream.getvalue())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--merge',action='store_true')
    cli.add_argument('--workers',type=int,choices=range(1,5),default=2)
    args=cli.parse_args()
    print('Maximum coupling error on toy laws',check_strategy())
    jobs=[(args.root,args.out,d,m,args.merge) for d in paired.DOMAINS for m in paired.LLMS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        counts=np.sum(list(pool.map(process,jobs)),axis=0)
    assert counts.sum()==3*603*N
    print('Matched conditional, matched pooled and residual',counts)
