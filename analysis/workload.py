"""Compare accepted-reply budgets using previously recorded CelebA planner pools.

    python analysis/workload.py --protocol code/protocol --output workload.json
    python analysis/workload.py --extract ROOT --protocol code/protocol --workers 3 --output workload.json

Only NumPy is needed for offline replay. Extraction also requires SciPy and
CPU PyTorch. It reads historical accepted answers and empirical reference
labels, never a model endpoint. Published data contain scalar scores by test
pair and aggregate diagnostics, without replies, training labels or weights.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np
import paired
import trees
import grid
from channel import save

FILE=Path(__file__).with_name('workload_scores.json.gz')
PROTOCOL=FILE.parents[1]/'code/protocol'
MODELS=paired.LLMS+('gpt-5.4-mini','claude-haiku-4-5')
ARMS=('empty','pooled','reweighted','conditional')
FAMILIES=('mixture','table')
KEYS=('teacher_tv','target_tv','teacher_nll','target_nll')
M,N,K,C=10,200,16,256
BUDGET=7480
STEPS=4000
FAMILY=len(FAMILIES)*(len(ARMS)-1)*len(KEYS)


def split(folder):
    edges,val,keep,groups=paired.protocol(folder)
    assert len(val)*M==BUDGET and keep.sum()==56 and len(np.unique(groups[keep]))==55
    assert len(paired.read(folder/'attrs_selected.json'))==K
    assert paired.read(folder/'capacity.json')['selected_C']==C
    return edges,sorted(val),keep,groups


def accepted(path,model,split,keys,n):
    """Use the same sorted-key lookup and accepted prefix as same_info_baselines.py."""
    pool=path/f'llm_plans_{model}_{split}.npz'
    with np.load(pool) as z:
        names={trees.key(json.loads(k)):k for k in z}
        assert len(names)==len(z) and set(keys)<=names.keys()
        if split!='test':assert set(keys)==names.keys()
        result={}
        sizes=set()
        for key in keys:
            name=json.dumps({str(k):v for k,v in key})
            assert names[key]==name
            values=z[name]
            assert values.ndim==2 and values.shape[1]==K and len(values)>=n
            assert np.isin(values,(0,1)).all()
            assert all((values[:,i]==v).all() for i,v in key)
            sizes.add(len(values))
            result[key]=values[:n]
    assert len(sizes)==1
    size=sizes.pop()
    if split=='uncond' or model not in paired.LLMS:
        assert size==n
    stats=paired.read(path/f'llm_plans_{model}_{split}_stats.json')
    assert stats['calls']-stats['rejected']>=size*len(keys)
    return result,dict(available_per_request=size,retained_per_request=n,
                       calls_in_archive=stats['calls'],rejections=stats['rejected'])


def frequency(x):
    assert x.shape==(BUDGET,K)
    return np.bincount(x@(1<<np.arange(K)),minlength=1<<K)


def inverse(raw,A):
    """One inverse-coverage pass with plug-in masses from the structured pool."""
    masses=(A@raw)/BUDGET
    assert np.min(masses)>=M/BUDGET
    h=(A.T@(1./masses))/len(masses)
    assert h.min()>0  # the fitting requests cover this binary cube
    weight=1./h
    counts=raw*weight
    ess=counts.sum()**2/(raw@(weight**2))
    counts*=BUDGET/counts.sum()
    # A pooled record has mean coverage 1 under these empirical masses.
    np.testing.assert_allclose(raw@h,BUDGET,atol=1e-9,rtol=0)
    return counts,float(ess)


def mixture(states,counts,requests,conditional):
    """Exact full-batch objective on distinct states, identical initialization."""
    import torch
    from refit import scores
    x=torch.tensor(states[counts>0],dtype=torch.float32)
    w=torch.tensor(counts[counts>0]/counts.sum(),dtype=torch.float32)
    values=torch.zeros(len(requests),K)
    observed=torch.zeros_like(values)
    for j,s in enumerate(requests):
        for k,v in s:
            observed[j,k]=1
            values[j,k]=v
    a=torch.zeros(C,requires_grad=True)
    b=torch.randn(C,K,generator=torch.Generator().manual_seed(0),requires_grad=True)
    opt=torch.optim.Adam([a,b],lr=.05)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss=-(w@scores(a,b,x))
        if conditional:
            loss=loss+scores(a,b,values,observed).mean()
        loss.backward()
        opt.step()
    logits=b.detach().double().numpy()
    offset=a.detach().double().log_softmax(0).numpy()-np.logaddexp(logits,0.).sum(1)
    law=np.concatenate([np.exp(block@logits.T+offset).sum(1)
                        for block in np.array_split(states,64)])
    assert np.isfinite(loss.item()) and np.isfinite(law).all()
    return law


def extract(job):
    import torch
    from refit import test_gradient
    torch.set_num_threads(1)
    test_gradient()
    root,folder,model=job
    start=perf_counter()
    path=root/'repro/results_v2'
    edges,requests,keep,_=split(folder)
    assert paired.read(path/'edges_validation.json')==paired.read(folder/'edges_validation.json')
    assert paired.read(path/'edges_test.json')==edges
    attrs=paired.read(folder/'attrs_selected.json')
    assert paired.read(root/'repro/runs_v2/attrs_selected.json')==attrs
    empty,a=accepted(path,model,'uncond',[()],BUDGET)
    train,b=accepted(path,model,'validation',requests,M)
    plain=frequency(empty[()])
    raw=frequency(np.concatenate(list(train.values())))
    states=trees.states(K)
    A=grid.incidence(states,requests)
    corrected,ess=inverse(raw,A)
    laws,diag=grid.fit(raw,A,np.full(len(requests),M,dtype=float))
    smooth=lambda freq:(freq+1/len(states))/(BUDGET+1)
    table=np.column_stack([smooth(plain),laws['pooled'],smooth(corrected),laws['conditional']])
    fit=[]
    for arm,freq in zip(ARMS,(plain,raw,corrected,raw)):
        fit.append(mixture(states,freq,requests,arm=='conditional'))
        print(model,arm,'elapsed',round(perf_counter()-start,2),flush=True)
    joint=np.column_stack([*fit,table])
    np.testing.assert_allclose(joint.sum(0),1.,atol=1e-10,rtol=0)
    assert (joint>0).all()
    # References are accessed only after completing every fit.
    ids=np.flatnonzero(keep).tolist()
    parents=[trees.key(edges[i]['coarse']) for i in ids]
    assert len(set(parents))==len(ids) and set(parents).isdisjoint(requests)
    teacher,c=accepted(path,model,'test',parents,N)
    population=paired.train(root,'celeba',attrs)
    scores=[]
    for i,key in zip(ids,parents):
        x=trees.score(joint,states,edges[i],teacher[key],population)
        scores.append(x[:,[0,1,5,6]].reshape(len(FAMILIES),len(ARMS),len(KEYS)))
    print(model,'finished in',round(perf_counter()-start,2),'seconds',flush=True)
    return dict(ids=ids,scores=np.array(scores).tolist(),
                diagnostics=dict(distinct_empty=int((plain>0).sum()),
                    distinct_pooled=int((raw>0).sum()),effective_records=ess,
                    table_solver=diag,pools=dict(empty=a,validation=b,test=c)))

def intervals(x,w,family):
    """Both model families and all four metrics share the same resampled clusters."""
    out={}
    for j,name in enumerate(FAMILIES):
        a=x[:,j]
        means={arm:dict(zip(KEYS,z.tolist())) for arm,z in zip(ARMS,a.mean(0))}
        changes=a[:,3:4]-a[:,:3]
        samples=(w@changes.reshape(len(x),-1)).reshape(len(w),3,4)
        adj={}
        for idx,arm in enumerate(ARMS[:-1]):
            adj[arm]={k:paired.ci(v,t,.05/family)
                      for k,v,t in zip(KEYS,changes.mean(0)[idx],samples[:,idx].T)}
        out[name]=dict(means=means,conditional_minus=adj)
    return out


def linked_shards(edges,groups):
    # Qwen3 test shards can reuse seeds at matching positions. Repeat the
    # macro analysis linking such positions before restricting to held-out pairs.
    g=groups.copy()
    order={}
    for e in edges:
        s={int(k):v for k,v in e['coarse'].items()}
        r=e['refinement_factor']
        for p in (s,s|{r:0},s|{r:1}):
            order.setdefault(trees.key(p),e['id'])
    ids=list(order.values())
    for a,b in zip(ids[::2],ids[1::2]):
        g[g==g[b]]=g[a]
    return g


def summary(records,folder):
    edges,_,keep,g=split(folder)
    ids=np.flatnonzero(keep).tolist()
    assert set(records)==set(MODELS)
    out=dict(records=BUDGET,requests=BUDGET//M,accepted_per_request=M,teacher_per_parent=N,
             pairs=len(ids),clusters=len(np.unique(g[keep])),steps=STEPS,seed=0,components=C,
             bootstrap=paired.B,macro_contrasts=FAMILY,individual_contrasts=FAMILY*len(MODELS),
             diagnostics={},models={})
    w=paired.weights(g[keep])
    rows=[]
    for model in MODELS:
        rec=records[model]
        assert rec['ids']==ids
        diag=rec['diagnostics']
        assert diag['table_solver']['relative_residual']<=grid.TOL
        assert 0<diag['effective_records']<=BUDGET
        assert diag['pools']['test']['retained_per_request']==N
        out['diagnostics'][model]=diag
        x=np.asarray(rec['scores'])
        assert x.shape==(len(ids),2,4,4) and np.isfinite(x).all()
        assert x.min()>=-1e-12 and x[:,:,:,:2].max()<=1+1e-12
        out['models'][model]=intervals(x,w,FAMILY*len(MODELS))
        rows.append(x)
    avg=np.mean(rows,axis=0)
    out['macro']=intervals(avg,w,FAMILY)
    linked=linked_shards(edges,g)[keep]
    out['linked_clusters']=len(np.unique(linked))
    assert out['linked_clusters']==31
    out['linked_macro']=intervals(avg,paired.weights(linked),FAMILY)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=PROTOCOL)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extract',type=Path)
    p.add_argument('--workers',type=int,choices=(1,2,3,4),default=1)
    args=p.parse_args()
    folder=args.protocol/'celeba'
    if args.extract:
        jobs=[(args.extract,folder,m) for m in MODELS]
        if args.workers==1:
            records=dict(zip(MODELS,map(extract,jobs)))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                records=dict(zip(MODELS,pool.map(extract,jobs)))
        summary(records,folder)
        blob=json.dumps(records,separators=(',',':'),allow_nan=False).encode()
        save(FILE,gzip.compress(blob,mtime=0))
    result=summary(json.loads(gzip.decompress(FILE.read_bytes())),folder)
    save(args.output,(json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
