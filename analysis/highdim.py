"""Exact multi-step completion tests on held-out image annotations (CPU).

    python analysis/highdim.py --protocol code/protocol --output highdim.json
    python analysis/highdim.py --extract ROOT --protocol code/protocol --output highdim.json

Offline replay reads only per-cluster scalar sums and timing summaries.
Extraction expects ROOT/data/celeba64/{attrs40.npy,attrs40_names.json,splits.npz}
and ROOT/data/{cub/{attrs312.npy,species.npy},sun/{labels_image.npy,category.npy}}.
Use the original CelebA partition and binary annotations. For CUB store one
row per image and column per attribute in ascending ID order, with the
is_present field and zero-based species ID. For SUN use labels_cv >= .66 in
images.mat order with category IDs from np.unique of parent directory paths.
The smaller main-paper requests and the category-level label matrices used
there play no role in this study. No raw annotations are distributed.

A request reveals a quarter of the attributes. Select eight new fields and
an additional probe uniformly without replacement. Compare the joint law of
d fields plus the probe in a single answer to that of d one-bit requests
(revealing previous sampled values) followed by the probe. Evaluate both
orders by exact enumeration. For predictive scoring, use the actual held-out
values, not sampled branches. A separate score measures the change in probe
log loss after observing eight actual labels.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.special import logsumexp, expit, logit

from channel import save

FILE=Path(__file__).with_name('highdim_scores.json.gz')
DIMS={'celeba':40,'sun':64,'cub':128}
N=1024
DEPTHS=(1,2,4,8)
METHODS=('tree','masked','pooled','conditional')
SEEDS=(0,1,2)
C=32
STEPS=600
BASE=20261212
B=100_000
METRICS=('nll','forward_nll','reverse_nll','brier','probe_start','probe_end','probe_change',
         *(f'direct_tv_{d}' for d in DEPTHS),*(f'order_tv_{d}' for d in DEPTHS))


def check_protocol(p):
    names=json.loads((p/'celeba/attrs40_names.json').read_text())
    assert len(set(names))==40
    for d in ('cub','sun'):
        assert len(json.loads((p/d/'attrs_selected.json').read_text()))<DIMS[d]
    return names


def data(root,domain,names):
    """Separate categories before column selection. No benchmark test labels are fitted."""
    k=DIMS[domain]
    rng=np.random.default_rng([BASE,k])
    base=root/'data'/('celeba64' if domain=='celeba' else domain)
    if domain=='celeba':
        assert names==json.loads((base/'attrs40_names.json').read_text())
        all_rows=np.load(base/'attrs40.npy')
        with np.load(base/'splits.npz') as split:
            tr,te=split['train'],split['test']
        assert not np.intersect1d(tr,te).size
        group=np.arange(len(all_rows))
    else:
        if domain=='cub':
            all_rows=np.load(base/'attrs312.npy')
            group=np.load(base/'species.npy')
            assert all_rows.shape==(11788,312) and len(np.unique(group))==200
        else:
            all_rows=np.load(base/'labels_image.npy')
            group=np.load(base/'category.npy')
            assert all_rows.shape==(14340,102) and len(np.unique(group))==717
        assert len(np.unique(np.packbits(all_rows,axis=1),axis=0))>10000
        levels=np.unique(group)
        held=rng.permutation(levels)[:int(np.ceil(.2*len(levels)))]
        test=np.isin(group,held)
        tr,te=np.flatnonzero(~test),np.flatnonzero(test)
        assert not np.intersect1d(group[tr],group[te]).size
    assert np.isin(all_rows,(0,1)).all()
    # Largest binary variances. Break ties by original column number.
    cols=np.sort(np.argsort(np.abs(all_rows[tr].mean(0)-.5),kind='stable')[:k])
    x=all_rows[tr][:,cols].astype(float)
    chosen=rng.choice(te,N,replace=False)
    _,groups=np.unique(group[chosen],return_inverse=True)
    y=all_rows[chosen][:,cols].astype(int)
    lengths=rng.integers(1,k//4,size=len(x))
    mask=rng.random(x.shape).argsort(1).argsort(1)<lengths[:,None]
    ranks=rng.random(y.shape).argsort(1)
    parent=np.where(ranks.argsort(1)<k//4,y,-1)
    fields=ranks[:,k//4:k//4+9]
    assert mask.sum(1).max()<np.min((parent>=0).sum(1))
    assert (np.take_along_axis(parent,fields,1)<0).all()
    meta=dict(train=len(x),heldout=len(te),clusters=int(groups.max()+1),k=k,
              heldout_clusters=len(np.unique(group[te])),columns=cols.tolist())
    return meta,x,mask,groups,parent,fields,np.take_along_axis(y,fields,1)


def normlog(a):
    return a-logsumexp(a,axis=1,keepdims=True)


def fit(x,mask,seed,method):
    """Adam with identical sampled record indices and schedules for both mixtures."""
    rng=np.random.default_rng(seed)
    n,k=x.shape
    offset=logit((x.sum(0)+.5)/(n+1))
    if method=='masked':
        params=[np.zeros((2*k,k)),offset]
    else:
        params=[offset+(.5*rng.standard_normal((C,k))),np.zeros(C)]
    first=[np.zeros_like(t) for t in params]
    second=[np.zeros_like(t) for t in params]
    batches=np.random.default_rng([seed,1])
    for step in range(1,STEPS+1):
        ii=batches.integers(n,size=512)
        z,m=x[ii],mask[ii]
        a,b=params
        if method=='masked':
            design=np.column_stack((m*z,m*(1-z)))
            diff=(z-expit(design@a+b))*(~m)
            grad=[design.T@diff/len(z)-a/n,diff.mean(0)]
        else:
            sp=np.logaddexp(a,0)
            full=np.exp(normlog(z@a.T+(b-sp.sum(1))))
            if method=='conditional':
                obs=np.exp(normlog((z*m)@a.T-m@sp.T+b))
                gt=full.T@z-obs.T@(m*z)-(full.sum(0)[:,None]-obs.T@m)*expit(a)
            else:
                obs=np.exp(b-logsumexp(b))
                gt=full.T@z-full.sum(0)[:,None]*expit(a)
            grad=[gt/len(z),(full-obs).mean(0)]
        for t,u,v,g in zip(params,first,second,grad):
            u*=.9
            u+=.1*g
            v*=.999
            v+=.001*g*g
            t+=.04*(u/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return Masked(*params) if method=='masked' else Mixture(*params)


def take(a,fields):
    return np.take_along_axis(a,fields,axis=1)


class Masked:
    """Each bit has its own masked logistic regression. Draw open bits independently."""
    def __init__(self,a,b):
        self.a,self.b=a,b

    def next_prob(self,s,f):
        return take(expit(np.column_stack((s==1,s==0))@self.a+self.b),f)

    def direct(self,s,f,states):
        p=self.next_prob(s,f)
        return np.exp(np.log(p)@states.T+np.log1p(-p)@(1-states).T)


class Mixture:
    def __init__(self,a,b):
        self.p=expit(a)
        self.logs=np.log(self.p)
        self.logc=np.log1p(-self.p)
        self.b=b

    def posterior(self,s):
        return np.exp(normlog((s==1)@self.logs.T+(s==0)@self.logc.T+self.b))

    def next_prob(self,s,f):
        return take(self.posterior(s)@self.p,f)

    def direct(self,s,f,states):
        # Sum products of Bernoulli probabilities directly, in bounded blocks.
        posterior=self.posterior(s)
        result=[]
        for lo in range(0,len(s),64):
            q=posterior[lo:lo+64,:,None]
            for pos,idx in enumerate(f[lo:lo+64].T):
                p=self.p[:,idx].T[:,:,None]
                q=np.concatenate([q*(1-p),q*p],2)
            result.append(q.sum(1))
        return np.vstack(result)


class Tree:
    """Chow--Liu with one uniform pseudo-record and exact sum-product inference."""
    def __init__(self,x):
        n,k=x.shape
        p=(x.sum(0)+.5)/(n+1)
        p11=(x.T@x+.25)/(n+1)
        p10=p[:,None]-p11
        pair=np.stack([1-p11-p10-p10.T, p10.T, p10,p11],2).reshape(k,k,2,2)
        marg=np.column_stack((1-p,p))
        mi=(pair*np.log(pair/(marg[:,None,:,None]*marg[None,:,None,:]))).sum((2,3))
        chosen=np.zeros(k,bool)
        chosen[0]=True
        self.root=marg[0]
        self.arcs=[]
        for _ in range(k-1):
            a,b=np.unravel_index(np.argmax(np.where(chosen[:,None]&~chosen[None,:],mi,-np.inf)),mi.shape)
            chosen[b]=True
            self.arcs.append((a,b,pair[a,b]/marg[a,:,None]))

    def evidence(self,s):
        # Postorder upward messages. Unknown bits permit both values.
        lo,hi=(s.T!=1).astype(float),(s.T!=0).astype(float)
        for a,b,q in reversed(self.arcs):
            lo[a]*=q[0,0]*lo[b]+q[0,1]*hi[b]
            hi[a]*=q[1,0]*lo[b]+q[1,1]*hi[b]
        return self.root[0]*lo[0]+self.root[1]*hi[0]

    def next_prob(self,s,f):
        assert f.shape[1]==1
        plus=s.copy()
        plus[np.arange(len(s)),f[:,0]]=1
        return (self.evidence(plus)/self.evidence(s))[:,None]

    def direct(self,s,f,states):
        q=np.repeat(s,len(states),axis=0)
        q[np.arange(len(q))[:,None],np.repeat(f,len(states),axis=0)]=np.tile(states,(len(s),1))
        mass=self.evidence(q).reshape(len(s),-1)
        return mass/mass.sum(1,keepdims=True)

def path(model,s,f):
    """Build paths by new one-bit queries. Earlier draws become observations."""
    mass=np.ones((len(s),1))
    a=s.copy()
    for t in range(f.shape[1]):
        pos=np.repeat(f[:,t],mass.shape[1])
        p=model.next_prob(a,pos[:,None]).reshape(mass.shape)
        mass=np.concatenate((mass*(1-p),mass*p),axis=1)
        if t+1<f.shape[1]:
            child=a.reshape(len(s),-1,a.shape[1])
            a=np.concatenate((child,child),axis=1).reshape(-1,a.shape[1])
            y=np.repeat(f[:,t],mass.shape[1])
            a[np.arange(len(a)),y]=np.tile(np.repeat([0,1],mass.shape[1]//2),len(s))
    return mass


def binary_loss(p,y):
    return -np.log(np.where(y==1,p,1-p))


def test(model,s,f,y):
    """Each row receives the same context and held-out fields for every method."""
    prior=model.next_prob(s,f[:,8:9]).ravel()
    more=s.copy()
    more[np.arange(len(s))[:,None],f[:,:8]]=y[:,:8]
    post=model.next_prob(more,f[:,8:9]).ravel()
    a,b=(binary_loss(p,y[:,8]) for p in (prior,post))
    scores=dict(probe_start=a,probe_end=b,probe_change=b-a)
    for d in DEPTHS:
        positions=[*range(d),8]
        cols=f[:,positions]
        rev=np.r_[np.arange(d)[::-1],d]
        bits=1<<np.arange(d+1)
        states=((np.arange(2**(d+1))[:,None]&bits)>0).astype(int)
        direct=model.direct(s,cols,states)
        forward=path(model,s,cols)
        backward=path(model,s,cols[:,rev])[:,states[:,rev]@bits]
        for probs in (direct,forward,backward):
            assert (probs>0).all()
            np.testing.assert_allclose(probs.sum(1),1,rtol=0,atol=2e-11)
        scores[f'direct_tv_{d}']=np.abs(direct-forward).sum(1)/2
        scores[f'order_tv_{d}']=np.abs(forward-backward).sum(1)/2
        if d==8:
            code=y@bits
            for key,probs in zip(('nll','forward_nll','reverse_nll'),(direct,forward,backward)):
                scores[key]=-np.log(probs[np.arange(len(y)),code])/9
            scores['brier']=np.square(direct@states-y).mean(1)
            # The path's last-step posterior must score the actual ninth bit.
            ix=code%256
            u=forward[np.arange(len(y)),ix]
            v=forward[np.arange(len(y)),ix+256]
            np.testing.assert_allclose(post,v/(u+v),atol=1e-12,rtol=0)
    return np.column_stack([scores[k] for k in METRICS])


def run(root,domain,names):
    """CPU times are measured once on the collection host and replayed thereafter."""
    meta,x,mask,groups,parent,f,y=data(root,domain,names)
    print(domain,meta['train'],meta['clusters'],'clusters',flush=True)
    meta['sizes']=np.bincount(groups).tolist()
    meta['methods']={}
    for method in METHODS:
        rows=[]
        for seed in ((0,) if method=='tree' else SEEDS):
            start=perf_counter()
            model=Tree(x) if method=='tree' else fit(x,mask,seed,method)
            elapsed=perf_counter()-start
            timing=[]
            for _ in range(8):
                t=perf_counter()
                model.next_prob(parent,f[:,8:9])
                timing.append((perf_counter()-t)*1e6/len(parent))
            values=np.vstack([test(model,parent[i:i+32],f[i:i+32],y[i:i+32])
                              for i in range(0,N,32)])
            assert np.isfinite(values).all()
            maximum=values[:,7:].max()
            if method!='masked':assert maximum<1e-10
            sums=np.zeros((len(meta['sizes']),len(METRICS)))
            np.add.at(sums,groups,values)
            rows.append(dict(seed=seed,fit_seconds=elapsed,query_us=float(np.median(timing[1:])),
                             max_tv=float(maximum),sums=sums.tolist()))
            print(domain,method,seed,'sec',round(perf_counter()-start,2),'mean',
                  values.mean(0).round(5),flush=True)
        meta['methods'][method]=rows
    return meta

def summarize(data):
    """All intervals are paired by record (CelebA) or held-out category."""
    assert set(data)==DIMS.keys()
    output=dict(n=N,depths=DEPTHS,components=C,seeds=SEEDS,steps=STEPS,
                resamples=B,base_seed=BASE,domains={})
    for domain,k in DIMS.items():
        rec=data[domain]
        sizes=np.asarray(rec['sizes'])
        count=len(sizes)
        assert rec['k']==k and count==rec['clusters'] and (sizes>0).all() and sizes.sum()==N
        result={key:val for key,val in rec.items() if key not in ('methods','sizes')}
        result['methods']={}
        totals={}
        for method in METHODS:
            rows=rec['methods'][method]
            assert [v['seed'] for v in rows]==([0] if method=='tree' else list(SEEDS))
            sums=np.array([v['sums'] for v in rows])
            assert sums.shape==(len(rows),count,len(METRICS)) and np.isfinite(sums).all()
            assert (sums[:,:,7:]>=0).all() and (sums[:,:,7:]<=sizes[:,None]).all()
            np.testing.assert_allclose(sums[:,:,5]-sums[:,:,4],sums[:,:,6],atol=1e-11,rtol=0)
            peak=max(v['max_tv'] for v in rows)
            if method!='masked':
                assert peak<1e-10
                np.testing.assert_allclose(sums[:,:,0],sums[:,:,2],atol=1e-10,rtol=0)
            totals[method]=sums.mean(0)
            summary={m:float(v) for m,v in zip(METRICS,totals[method].sum(0)/N)}
            summary.update(seed_nll=(sums[:,:,0].sum(1)/N).tolist(),max_tv=peak)
            for t in ('fit_seconds','query_us'):
                summary[t]=float(np.median([r[t] for r in rows]))
            result['methods'][method]=summary
        # Bootstrap the mean of the seed-specific losses, not predictions
        # from an ensemble. Cluster weights also determine each denominator.
        stat={f'conditional_minus_{m}_nll':totals['conditional'][:,0]-totals[m][:,0]
              for m in METHODS[:-1]}
        for m in METHODS:
            stat[m+'_probe_change']=totals[m][:,6]
        for key in ('direct_tv_8','order_tv_8'):
            stat['masked_'+key]=totals['masked'][:,METRICS.index(key)]
        a=np.column_stack(list(stat.values()))
        rng=np.random.default_rng([BASE,k,1])
        boot=[]
        for start in range(0,B,1000):
            w=rng.multinomial(count,np.full(count,1/count),size=min(1000,B-start))
            boot.append((w@a)/(w@sizes)[:,None])
        quant=np.quantile(np.vstack(boot),[.025,.975],axis=0)
        result['pointwise']={key:[float(col.sum()/N),*q.tolist()]
                             for key,col,q in zip(stat,a.T,quant.T)}
        output['domains'][domain]=result
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=FILE.parents[1]/'code/protocol')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--extract',type=Path,help='Re-fit from local image annotations')
    parser.add_argument('--workers',type=int,default=1,choices=(1,2,3))
    args=parser.parse_args()
    names=check_protocol(args.protocol)
    if args.extract:
        if args.workers==1:
            records={d:run(args.extract,d,names) for d in DIMS}
        else:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                work={d:pool.submit(run,args.extract,d,names) for d in DIMS}
                records={d:f.result() for d,f in work.items()}
        summarize(records)
        blob=json.dumps(records,separators=(',',':'),allow_nan=False).encode()
        save(FILE,gzip.compress(blob,mtime=0))
    result=summarize(json.loads(gzip.decompress(FILE.read_bytes())))
    save(args.output,(json.dumps(result,indent=2,allow_nan=False)+'\n').encode())


if __name__=='__main__':
    main()
