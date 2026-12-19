"""Exact measurement of Monte Carlo center error on the original 60 fitted pairs.

The estimator in scalable.fit only sees the two mixtures and fitting
requests. The benchmark enumerates their distributions *after* fitting to
measure optimization error against the independent matrix-balancing solution.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time
import numpy as np
from scipy.special import logsumexp
import paired, radius, compromise as line, trees
import scalable as sc

FILE=Path(__file__).with_name("sample_center_scores.json.gz")
COUNTS=(8,32,128)
REPS=3
BASE=2026121209

def risk_builder(a,b,idx):
    # Linear cross entropy + the request log normalizers.
    marg=np.zeros((len(a),2))
    H=np.zeros(2)
    for zz,j in enumerate((a,b)):
        for ii in idx:
            p=j[ii]/j[ii].sum()
            marg[ii,zz]+=p
            H[zz]+=p@np.log(p)
    def score(q):
        return ((H-marg.T@np.log(q)+np.log([q[i].sum() for i in idx]).sum())/len(idx)).tolist()
    return score


def task(arg):
    fits,d,m,s,validation,test,k=arg
    with np.load(fits/f"{d}_{m}_seed{s}.npz") as z:
        assert int(z["seed"])==s
        experts=[sc.Mixture(z[t+"_logits"], z[t+"_log_pi"]) for t in ("conditional","pooled")]
    req=np.full((len(validation),k),-1,np.int8)
    for j,r in enumerate(validation):
        for col,v in r:req[j,col]=v
    runs=[]
    for n in COUNTS:
        for rep in range(REPS):
            t0=time.perf_counter()
            c=sc.fit(*experts,req,n=n,seed=[BASE,paired.DOMAINS.index(d),paired.LLMS.index(m),s,n,rep])
            runs.append((n,rep,c,time.perf_counter()-t0))
    grid=trees.states(k)
    a,b=(np.exp(e.logmass(grid)) for e in experts)
    assert max(abs(1-a.sum()),abs(1-b.sum()))<1.e-10
    problem=radius.Workload(k,validation)
    q,cert=problem.solve(a,b)
    train_risk=risk_builder(a,b,problem.idx)
    test_idx=[line.indices(np.arange(len(grid)),r) for r in test]
    test_risk=risk_builder(a,b,test_idx)
    exact=dict(train=train_risk(q),test=test_risk(q),weight=cert['weight'])
    np.testing.assert_allclose(exact['train'],cert['from_a'],rtol=0,atol=1e-8)
    metrics=[]
    def source(logits):
        return problem.cover(np.exp(logits-logits.max()))*np.exp(logits.max())
    # Compute the formula using a Walsh transform and compare pointwise
    # with the production code on a fixed probe instead of using the transform
    # during estimation.
    rows=np.random.default_rng(374).choice(len(grid),256,replace=False)
    for n,rep,c,elapsed in runs:
        w=c.weight
        est=(w*a*source(c.af)+(1-w)*b*source(c.ag))/source(c.a)
        np.testing.assert_allclose(np.log(est[rows]),c.logmass(grid[rows]),atol=1.e-8,rtol=0)
        est/=est.sum()
        tv=np.mean([np.abs(q[i]/q[i].sum()-est[i]/est[i].sum()).sum()/2 for i in test_idx])
        metrics.append(dict(n=n,rep=rep,train=train_risk(est),test=test_risk(est),
                            tv=tv,weight=w,seconds=elapsed,rows=c.stats['rows'],unique=c.stats['unique']))
    print(d,m,s,"done",round(sum(x[-1] for x in runs),3),"s",flush=True)
    return dict(domain=d,planner=m,fit=s,exact=exact,metrics=metrics)


def extract(args):
    jobs=[]
    for d in paired.DOMAINS:
        e,val,keep,_=paired.protocol(args.protocol/d)
        te=[trees.key(e[i]['coarse']) for i in np.flatnonzero(keep)]
        k=len(paired.read(args.protocol/d/'attrs_selected.json'))
        jobs.extend((args.fits,d,m,s,sorted(val),te,k) for s in line.SEEDS for m in paired.LLMS)
    jobs.sort(key=lambda x:(x[3],paired.DOMAINS.index(x[1])))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        return list(ex.map(task,jobs))


def summarize(data,protocol):
    truth=radius.unpack(radius.FILE)
    prior=radius.unpack(line.FILE)['domains']
    ref={}
    for d in paired.DOMAINS:
        _,val,keep,_=paired.protocol(protocol/d)
        assert list(np.flatnonzero(keep))==truth[d]['ids']
        for m in paired.LLMS:
            meta=truth[d]['models'][m]
            _,rr,_,_,_=line.replay(prior[d]['models'][m])
            for s in line.SEEDS:
                t=meta['fits'][s]
                ref[d,m,s]=([t['from_a'],t['from_b']],meta['test'][s],t['weight'],max(rr[1,1,s,:2]),len(val))
    assert len(data)==len(ref)==60
    values={n:[] for n in COUNTS}
    exact=[]
    for item in data:
        key=item['domain'],item['planner'],item['fit']
        train,test,w,compare,reqs=ref.pop(key)
        b=item['exact']
        for left,right in [(train,b['train']),(test,b['test']),(w,b['weight'])]:
            np.testing.assert_allclose(left,right,atol=1.e-8,rtol=0)
        exact.append([max(train),max(test),compare])
        assert [(r['n'],r['rep']) for r in item['metrics']]==[(n,j) for n in COUNTS for j in range(REPS)]
        for r in item['metrics']:
            n=r['n']
            assert 0<r['unique']<=r['rows']==2*n*reqs
            gap=max(r['train'])-max(train)
            assert gap>=-1.e-8 and r['seconds']>0 and 0<r['weight']<1 and 0<=r['tv']<=1
            values[n].append([gap,max(r['train']),max(r['test']),max(r['test'])-max(test),
                              r['tv'],abs(w-r['weight']),r['seconds'],max(r['test'])<compare])
    def stats(x):
        return dict(mean=float(np.mean(x)),median=float(np.median(x)),max=float(np.max(x)),min=float(np.min(x)))
    result=dict(fits=len(exact),reps=REPS,truth=dict(zip(('fit','test','prior_test'),np.mean(exact,axis=0))),budgets={})
    for n,rows in values.items():
        a=np.array(rows)
        assert a.shape==(180,8) and np.isfinite(a).all()
        out=dict(zip(('gap','fit','test','change_test','tv','weight_error','seconds'),
                 (stats(v) for v in a[:,:7].T)))
        out['wins_test']=int(a[:,-1].sum())
        out['all_three']=int(a[:,-1].reshape(-1,REPS).all(1).sum())
        result['budgets'][str(n)]=out
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fits',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--protocol',type=Path,default=line.PROTOCOL)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    data=extract(args) if args.fits else radius.unpack(FILE)
    summary=summarize(data,args.protocol)
    if args.fits:
        line.write(FILE,gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
    line.write(args.output,json.dumps(summary,indent=2,allow_nan=False).encode())
    print(summary['truth'])
    for n,x in summary['budgets'].items():
        print(n,x['gap']['mean'],x['test']['mean'],x['tv']['mean'],x['wins_test'])
