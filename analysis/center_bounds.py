"""Independent upper bounds on the population minimax training gaps.

The inputs are fixed before validation. For each fitted center, generate
new iid plans from mu_w, in a namespace separate from all solver,
evaluation and conditional-sampling seeds. Log-mass calculations never
enumerate the state cube in the wide experiments. Replay reads sufficient
statistics only. All bounds concern the experts and the training workload.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
import scalable as sc
import wide_center as wide
from compromise import write

N=2**20
BASE=2026121217
TILTS=16
ALPHA=.05
FILE=Path(__file__).with_name('center_bounds_scores.json.gz')


def limits(c):
    # d_H = KL(b_H || b_a) <= osc(a_H - a). 0 <= u_H <= 1 / lambda_H.
    amps=np.array([np.ptp(v-c.a) for v in (c.af,c.ag)])
    top=1./np.array([c.weight,1.-c.weight])
    return np.maximum(1.,1.+top*(np.log(top)-1.+amps))


def scores(c,x):
    """Return two upper-gap scores with explicit upper endpoints.

    Each column is phi(u_H)+u_H KL(b_H||b_a) minus the pointwise
    contribution to the unconstrained JS lower bound. Integrate over
    the possible source requests instead of resampling the source.
    """
    mix=np.array([c.weight,1.-c.weight])
    req=c.requests
    if np.array_equal(req,wide.workload(x.shape[1])[0]):
        idx=x.astype(np.int32)+np.arange(x.shape[1])*2
        logs=np.stack([v[idx] for v in (c.af,c.ag,c.a)],axis=1)
    else:
        legal=sc._mask(x,req)
        logs=np.where(legal[:,None,:],np.stack([c.af,c.ag,c.a])[None,:,:],-np.inf)
    totals=logsumexp(logs,axis=2)
    lm=totals[:,:2]+np.column_stack([e.logmass(x) for e in (c.f,c.g)])
    ratio=lm-logsumexp(lm+np.log(mix),axis=1)[:,None]
    u=np.exp(ratio)
    np.testing.assert_allclose(u@mix,1.,rtol=0,atol=2e-12)
    post=logs-totals[...,None]
    p=np.exp(post[:,:2])
    target=np.logaddexp(post[:,0]+ratio[:,0,None]+np.log(mix[0]),
                        post[:,1]+ratio[:,1,None]+np.log(mix[1]))
    b=np.where(np.isfinite(post),post,0.)
    t=np.where(np.isfinite(target),target,0.)
    phi=1.-u+u*ratio
    h=phi+u*(p*(b[:,:2]-b[:,2:3])).sum(2)
    j=(phi+u*(p*(b[:,:2]-t[:,None])).sum(2))@mix
    z=h-j[:,None]
    assert np.isfinite(z).all() and np.all(z<=limits(c)+1.e-10)
    return z,j


def validate(c,n,seed):
    """Counts plus independent within-stratum sampling give unordered iid rows."""
    weights=np.array([c.weight,1.-c.weight])
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(n,(weights[:,None]*c.rho).ravel()).reshape(2,-1)
    zero=np.zeros(2)
    sums=zero.copy()
    squares=zero.copy()
    lower=0.
    seen=0
    for e,row in zip((c.f,c.g),counts):
        for i,num in enumerate(row):
            for start in range(0,num,2048):
                m=min(num-start,2048)
                x=e.sample(c.requests[i:i+1],m,rng)[0]
                z,j=scores(c,x)
                sums+=z.sum(0)
                squares+=(z*z).sum(0)
                lower+=j.sum()
                seen+=len(x)
    assert seen==n
    return dict(n=n,weight=c.weight,U=limits(c).tolist(),sums=sums.tolist(),
                squares=squares.tolist(),lower_estimate=lower/n)


def bounds(stats,count):
    n=stats['n']
    mean=np.array(stats['sums'])/n
    second=np.array(stats['squares'])/n
    clip=np.array(stats['U'])
    assert np.all(clip>=1) and np.all(mean*mean<=second+1.e-14)
    # Simultaneous one-sided inequalities for 2 scores, count centers, 16 tilts.
    lam=np.exp2(-np.arange(1,TILTS+1))[:,None]/clip
    penalty=np.log(count*2*TILTS/ALPHA)/(lam*n)+lam*second
    total=mean+np.min(penalty,axis=0)
    assert np.isfinite(total).all()
    return dict(weight=stats['weight'],n=n,gap_upper=float(max(0.,total.max())),
        mean=mean.tolist(),upper=total.tolist(),estimated_JS=stats['lower_estimate'])


def small_check():
    """A deliberately imperfect, independently perturbed center on six bits."""
    rng=np.random.default_rng(140)
    k=6
    req=wide.workload(k)[0]
    f,g=[sc.Mixture(rng.normal(size=(3,k)),rng.normal(size=3)) for _ in range(2)]
    c=sc.fit(f,g,req,n=32,seed=51)
    truth=sc.fit(f,g,req,n=None)
    c.a+=np.linspace(-.16,.16,len(c.a))
    c.weight=.42
    x=sc._cube(k)
    legal=sc._mask(x,req).T
    def joint(logm):
        t=legal*np.exp(logm)
        return c.rho[:,None]*t/t.sum(1)[:,None]
    def kl(a,b):
        return float(a[legal]@np.log(a[legal]/b[legal]))
    pf,pg=joint(f.logmass(x)),joint(g.logmass(x))
    pw=c.weight*pf+(1-c.weight)*pg
    q=joint(c.logmass(x))
    opt=joint(truth.logmass(x))
    mu=pw.sum(0)
    z,j=scores(c,x)
    np.testing.assert_allclose(j@mu,c.weight*kl(pf,pw)+(1.-c.weight)*kl(pg,pw),atol=1.e-12,rtol=0)
    b=legal*np.exp(c.a[:,None])
    joint_w=mu*b/b.sum(0)
    row=joint_w.sum(1)
    eff=c.rho@np.log(c.rho/row)
    for e,p in enumerate((pf,pg)):
        assert abs(mu@z[:,e]-(kl(p,q)+eff-j@mu))<1.e-12
    gap=max(kl(pf,q),kl(pg,q))-max(kl(pf,opt),kl(pg,opt))
    bound=max(mu@z)
    assert 0<=gap<=bound+1.e-12
    return dict(exact_gap=gap,expectation_bound=float(bound))


def extract(job):
    root,protocol,d=job
    (f,g),train,test,meta=wide.experts(root,d,wide.hd.check_protocol(protocol))
    k=meta['k']
    out=[]
    for i in range(wide.REPLICATES):
        c=sc.fit(f,g,train,n=256,seed=[wide.BASE,k,103,256,i])
        sample=validate(c,N,[BASE,k,i])
        out.append(sample)
        print(d,i,bounds(sample,9),flush=True)
    return d,out


def summary(records):
    ref=wide.summarize(json.loads(gzip.decompress(wide.FILE.read_bytes())))
    assert set(records)==set(wide.hd.DIMS)
    rows={}
    for d,ls in records.items():
        assert len(ls)==wide.REPLICATES
        rows[d]=[bounds(entry,len(records)*wide.REPLICATES) for entry in ls]
        fits=[v for v in ref['domains'][d]['fits'] if v['n']==256]
        for v,r in zip(fits,rows[d]):
            assert r['n']==N and abs(r['weight']-v['weight_conditional'])<1.e-9
    return dict(level=1.-ALPHA,centers=len(rows)*wide.REPLICATES,tilts=TILTS,
        small=small_check(),domains=rows,max_upper=max(i['gap_upper'] for v in rows.values() for i in v))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extract',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--protocol',type=Path,default=Path(__file__).resolve().parents[1]/'code/protocol')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.extract:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            data=dict(pool.map(extract,[(a.extract,a.protocol,d) for d in wide.hd.DIMS]))
    else:
        data=json.loads(gzip.decompress(FILE.read_bytes()))
    result=summary(data)
    if a.extract:write(FILE,gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
    write(a.output,json.dumps(result,indent=2,allow_nan=False).encode())
    print(result['max_upper'])
