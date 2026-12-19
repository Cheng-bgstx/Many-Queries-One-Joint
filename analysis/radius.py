"""Compatible information radius for the two fitted populations.

Using only the fitting workload, solve the unrestricted finite-state problem.
Extraction requires the paired mixture checkpoints and reference data. Replay
uses the per-fit objectives, numerical residuals, per-request scores and the
two previous analyses. It includes a separate exhaustive two-bit check.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
from scipy.optimize import brentq
import paired
import trees
import compromise as line
from interactions import mask_transform,walsh

FILE=Path(__file__).with_name('radius_scores.json.gz')
SEED=120926
KEYS=line.KEYS
ARMS=('conditional','pooled','half','line','radius')


class Workload:
    def __init__(self,k,requests):
        self.k=k
        self.r=requests
        self.basis=mask_transform(requests,k)
        self.mass=1./len(requests)
        codes=np.arange(1<<k)
        self.idx=[line.indices(codes,s) for s in requests]
        # Two complementary cylinders cover all plans. A third crosses both.
        self.left=requests.index(((0,0),))
        self.right=requests.index(((0,1),))
        self.bridge=next(i for i,s in enumerate(requests) if len(s)==1 and s[0][0]!=0)

    def norm(self,q):
        p=self.basis@walsh(q)
        for i in np.flatnonzero(p<1e-5):
            p[i]=q[self.idx[i]].sum()
        assert p.min()>0
        return p

    def cover(self,a):
        cov=walsh(self.basis.T@a)
        if cov.min()<1e-6*cov.max():
            cov.fill(0.)
            for v,idx in zip(a,self.idx):
                cov[idx]+=v
        assert cov.min()>0
        return cov

    def margins(self,p):
        mu=np.zeros_like(p)
        for idx in self.idx:
            col=p[idx]
            mu[idx]+=col/col.sum()
        return mu*self.mass

    def balance(self,mu,start):
        # Fit rows and columns alternately, retaining just the state weights.
        q=start
        for n in range(1,5001):
            p=mu/self.cover(self.mass/self.norm(q))
            err=np.abs(1.-p/q).max()
            q=p/p.sum()
            if err<2.e-10:
                return q,n
        raise ValueError(('matrix balancing did not converge',err))

    def coupling(self,q,mu):
        """Construct a nearly optimal feasible joint to bound suboptimality.

        Start with Q rescaled to the correct columns. Move row imbalance
        within allowed columns on a spanning tree. Report residuals after
        the moves as well as KL of the corrected coupling from Q.
        """
        a=self.mass/np.array([q[idx].sum() for idx in self.idx])
        c=np.zeros_like(q)
        for v,idx in zip(a,self.idx):
            c[idx]+=v
        z=mu/c
        delta=a*np.array([z[idx].sum() for idx in self.idx])-self.mass
        before=max(abs(delta))
        edits={}
        def send(i,j,x):
            # Remove delta[i] from (i,x), add it to (j,x).
            for key,move in [((i,x),-delta[i]),((j,x),delta[i])]:
                edits[key]=edits.get(key,0.)+move
            delta[j]+=delta[i]
            delta[i]=0.
        h0,h1,t=self.left,self.right,self.bridge
        for i,idx in enumerate(self.idx):
            if i in (h0,h1,t):
                continue
            x=idx[z[idx].argmax()]
            send(i,h1 if x%2 else h0,x)
        idx=self.idx[t]
        for i,j,parity in [(h1,t,1),(t,h0,0)]:
            cols=idx[idx%2==parity]
            send(i,j,cols[z[cols].argmax()])
        row=np.zeros(len(a))
        column=np.zeros_like(q)
        changes=[{} for _ in a]
        for (i,x),v in edits.items():
            changes[i][x]=v
        kl=0.
        for i,idx in enumerate(self.idx):
            ref=a[i]*q[idx]
            joint=a[i]*z[idx]
            for x,v in changes[i].items():
                pos=np.searchsorted(idx,x)
                assert idx[pos]==x
                joint[pos]+=v
            assert joint.min()>0.
            row[i]=joint.sum()
            column[idx]+=joint
            kl+=joint@np.log(joint/ref)
        row_err=max(abs(row-self.mass))
        col_err=np.abs(column-mu).sum()
        assert row_err<1e-12 and col_err<1e-11 and -1.e-12<kl<1.e-8
        return dict(initial=before,row=row_err,column_l1=col_err,kl=kl)

    def solve(self,a,b):
        u,v=self.margins(a),self.margins(b)
        ca=u@np.log(a)-np.mean([np.log(a[idx].sum()) for idx in self.idx])
        cb=v@np.log(b)-np.mean([np.log(b[idx].sum()) for idx in self.idx])
        q=.5*(a+b)
        trace=[]
        def gap(w):
            nonlocal q
            q,it=self.balance(w*u+(1.-w)*v,q)
            r=ca-cb-(u-v)@np.log(q)
            trace.append((w,r,it))
            return r
        lo,hi=.25,.75
        if gap(lo)<=0:
            lo=0.
        if gap(hi)>=0:
            hi=1.
        w=brentq(gap,lo,hi,xtol=1.e-11)
        gap(w)
        cert=self.coupling(q,w*u+(1.-w)*v)
        ra,rb,js,cost=direct(self.idx,a,b,q,w)
        assert abs(ra-rb)<1.e-8 and abs(w*ra+(1.-w)*rb-js-cost)<1.e-10
        assert abs(ra-rb-trace[-1][1])<1.e-9
        cert.update(weight=w,iterations=sum(t[2] for t in trace),from_a=ra,from_b=rb,js=js,cost=cost)
        return q,cert


def direct(indices,a,b,q,w):
    total=np.zeros(4)
    for idx in indices:
        p,r,f=(law[idx]/law[idx].sum() for law in (a,b,q))
        t=w*p+(1.-w)*r
        total+=[line.kl(p,f),line.kl(r,f),w*line.kl(p,t)+(1.-w)*line.kl(r,t),line.kl(t,f)]
    return total/len(indices)


def test_small():
    # For singleton cylinders on two bits, solve independently by a dense
    # epigraph program in three free state log odds.
    from scipy.optimize import minimize
    a=np.array([.1,.5,.12,.28])
    b=np.array([.53,.1,.32,.05])
    problem=Workload(2,[((j,v),) for j in (0,1) for v in (0,1)])
    q,cert=problem.solve(a,b)
    def law(z):
        x=np.exp(np.r_[0.,z[:3]])
        return x/x.sum()
    def margin(z):
        return z[-1]-direct(problem.idx,a,b,law(z),.5)[:2]
    fit=minimize(lambda z:z[-1],np.r_[0.,0.,0.,1.],method='SLSQP',
                 constraints={'type':'ineq','fun':margin},options={'ftol':1.e-13})
    assert fit.success and abs(fit.fun-cert['from_a'])<1.e-8
    assert np.max(abs(law(fit.x)-q))<1.e-6
    assert cert['cost']>0.
    p,c=problem.solve(a,a)
    line.close(p,a)
    return float(cert['from_a'])


def task(job):
    root,fits,protocol,d,m,requests,edges,ids=job
    folder=root/'repro'/('results_v2' if d=='celeba' else 'results_v2_'+d)
    attrs=paired.read(protocol/d/'attrs_selected.json')
    k=len(attrs)
    cap=paired.read(protocol/d/'capacity.json')['selected_C']
    n=(50 if m=='qwen3-8b' else 150) if d=='celeba' else 25
    a,b=line.fitted_laws(fits,d,m,trees.states(k),n*len(requests),cap)
    problem=Workload(k,requests)
    pairs=[problem.solve(x,y) for x,y in zip(a.T,b.T)]
    qs=np.column_stack([x for x,cert in pairs])
    # No test requests, labels or held-out teacher replies enter solve().
    test=trees.checked_pool(folder/f'llm_plans_{m}_test.npz',
               {trees.key(edges[i]['coarse']) for i in ids},1000 if d=='celeba' else 500,k,False)
    target=np.bincount(paired.train(root,d,attrs)@(1<<np.arange(k)),minlength=1<<k)
    rows,risks=[],[]
    for i in ids:
        e=edges[i]
        req=trees.key(e['coarse'])
        idx=line.indices(np.arange(len(a)),req)
        p,r,q=(law[idx]/law[idx].sum(0) for law in (a,b,qs))
        risks.append(np.stack([line.kl(p,q),line.kl(r,q)]))
        counts=np.bincount(test[req]@(1<<np.arange(k)),minlength=len(a))[idx]
        pop=target[idx]
        assert counts.sum()==len(test[req]) and pop.sum()==e['support']
        refs=np.column_stack([counts/counts.sum(),pop/pop.sum()])
        triples=np.array(list(combinations(range(k-len(req)),3)))
        h=trees.projection(np.column_stack((q,refs)),triples)
        rows.append(np.column_stack([trees.distance(h[:-2],h[-2]),trees.distance(h[:-2],h[-1]),-np.log(q).T@refs]))
    print(d,m,np.mean([c['from_a'] for _,c in pairs]),np.mean([c['cost'] for _,c in pairs]),flush=True)
    return d,m,dict(fits=[c for _,c in pairs],test=np.mean(risks,axis=0).T.tolist(),scores=np.array(rows).tolist())


def extract(args):
    jobs=[]
    result={}
    for d in paired.DOMAINS:
        edges,val,keep,_=paired.protocol(args.protocol/d)
        ids=np.flatnonzero(keep).tolist()
        result[d]=dict(ids=ids,models={})
        jobs.extend((args.extract,args.fits,args.protocol,d,m,sorted(val),edges,ids) for m in paired.LLMS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for d,m,item in pool.map(task,jobs):
            result[d]['models'][m]=item
    return result


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def summarize(data,protocol):
    old=unpack(line.FILE)['domains']
    base=unpack(line.REFERENCE)
    toy=test_small()
    rng=np.random.default_rng(SEED)
    fits,fit_risk,test_risk,settings=[],[],[],{}
    point=np.zeros((len(ARMS),len(KEYS)))
    rep=np.zeros((paired.B,)+point.shape)
    for d in paired.DOMAINS:
        edges,req,keep,groups=paired.protocol(protocol/d)
        ids=np.flatnonzero(keep).tolist()
        assert data[d]['ids']==old[d]['ids']==base[d]['ids']==ids
        rows=[]
        settings[d]={}
        for m in paired.LLMS:
            x=data[d]['models'][m]
            y=old[d]['models'][m]
            _,prior,js,_,_=line.replay(y)
            f=x['fits']
            assert len(f)==len(line.SEEDS)
            fits.extend(f)
            r=np.array([[c['from_a'],c['from_b']] for c in f])
            j=np.array([c['js'] for c in f])
            u=np.array([c['weight'] for c in f])
            p=np.array([c['cost'] for c in f])
            assert (u>=0.).all() and (u<=1.).all() and min(p)>=-1.e-10
            line.close(r[:,0]*u+r[:,1]*(1.-u),j+p)
            assert np.abs(np.diff(r,axis=1)).max()<1.e-8
            assert np.all(r.max(1)+1.e-8>=js[0])
            assert np.all(r.max(1)<=prior[0,1,:,:2].max(1)+1.e-8)
            both=np.stack((r,np.array(x['test'])))
            risks=np.concatenate((prior[:,:,:,:2],both[:,None]),axis=1).max(-1)
            assert risks.shape==(2,3,5) and np.isfinite(risks).all() and risks.min()>-1.e-10
            fit_risk.append(risks[0])
            test_risk.append(risks[1])
            scores=np.concatenate([line.reference_scores(base[d]['models'][m]).mean(2),
                      np.array(y['scores']),np.array(x['scores']).mean(1)[:,None]],axis=1)
            assert scores.shape==(len(ids),len(ARMS),len(KEYS))
            assert scores.min()>0 and scores[:,:,:2].max()<=1 and np.isfinite(scores).all()
            rows.append(scores)
            settings[d][m]=dict(weight=u.mean(),cost=p.mean(),js=j.mean(),
                                fit_risks=risks[0].mean(1).tolist(),test_risks=risks[1].mean(1).tolist(),
                                scores=scores.mean(0).tolist())
        rows=np.mean(rows,axis=0)
        # Resample each domain's disjoint request components, keeping all
        # planners, fits and comparators paired within a component.
        clusters,inv=np.unique(groups[keep],return_inverse=True)
        k=len(clusters)
        weights=rng.multinomial(k,np.full(k,1./k),size=paired.B)[:,inv.reshape(-1)]
        weights=weights/weights.sum(1,keepdims=True)
        point+=rows.mean(0)/len(paired.DOMAINS)
        rep+=(weights@rows.reshape(len(rows),-1)).reshape(rep.shape)/len(paired.DOMAINS)
    diff=point[-1]-point[:-1]
    boot=rep[:,-1:]-rep[:,:-1]
    scale=boot.std(0,ddof=1)
    assert scale.min()>0.
    maximum=np.max(abs((boot-diff)/scale),axis=(1,2))
    c=float(np.quantile(maximum,.95,method='higher'))
    band=np.stack((diff,diff-c*scale,diff+c*scale),axis=2)
    comparisons={a:dict(zip(KEYS,t.tolist())) for a,t in zip(ARMS[:-1],band)}
    def risks(raw):
        arr=np.concatenate(raw,axis=1)
        return dict(mean=dict(zip(ARMS[2:],arr.mean(1).tolist())),
                    lower=dict(zip(ARMS[2:-1],(arr[-1]<arr[:-1]).sum(1).tolist())))
    bounds=[abs(t['from_a']-t['from_b'])+max(0.,t['kl']) for t in fits]
    assert max(bounds)<1.e-8 and len(fits)==60
    checks={key:float(max(t[key] for t in fits)) for key in ['initial','row','column_l1','kl','iterations']}
    assert checks['row']<1.e-12 and checks['column_l1']<1.e-11
    u=[t['weight'] for t in fits]
    return dict(fits=len(fits),toy=toy,checks=checks,max_gap=max(bounds),seed=SEED,
                weight=[min(u),np.mean(u),max(u)],js=np.mean([t['js'] for t in fits]),
                cost=np.mean([t['cost'] for t in fits]),fit=risks(fit_risk),test=risks(test_risk),
                means={a:dict(zip(KEYS,z.tolist())) for a,z in zip(ARMS,point)},
                comparisons=diff.size,replicates=paired.B,critical=c,
                radius_minus_reference=comparisons,settings=settings)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--protocol',type=Path,default=line.PROTOCOL)
    cli.add_argument('--extract',type=Path)
    cli.add_argument('--fits',type=Path)
    cli.add_argument('--workers',type=int,choices=range(1,5),default=2)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if bool(args.extract)!=bool(args.fits):
        cli.error('--extract requires --fits and conversely')
    data=extract(args) if args.extract else unpack(FILE)
    answer=summarize(data,args.protocol)
    if args.extract:
        line.write(FILE,gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    line.write(args.output,(json.dumps(answer,indent=2,allow_nan=False)+'\n').encode())
    print(json.dumps({k:v for k,v in answer.items() if k!='settings'},indent=2))
