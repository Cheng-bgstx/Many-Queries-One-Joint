"""Independent scoring of pre-existing request classifiers.

Two planners, four domains, and three null hypotheses per setting. The family
has 24 tests. Use 16 newly sampled replies per request, not the earlier split.
The classifier training counts and regularizer are fixed by the old study.
The two e-tests and the conditional randomization test rely on the independence
assumptions made explicit in the paper. Offline replay uses only the compressed
histograms, the manifests, NumPy and SciPy.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np
import counts
import origin
import paired
from channel import save
from overlap import partition,collapse

FILE=Path(__file__).with_name('fresh_counts.json.gz')
MODELS=paired.LLMS[:2]
FAMILY=24
DRAWS=16
REPS=19999
ALPHA=0.05
SEED=14122026


def extract(folder,protocol):
    data={}
    subsequences=set()
    for d,domain in enumerate(paired.DOMAINS):
        edges,_,keep,_=paired.protocol(protocol/domain)
        ids=list(map(str,np.flatnonzero(keep)))
        k=len(paired.read(protocol/domain/'attrs_selected.json'))
        data[domain]={}
        for m,name in enumerate(MODELS):
            state=paired.read(folder/f'{domain}_{name}.json')
            meta=state['meta']
            assert meta==dict(domain=domain,model=name,n=DRAWS,
                  seed0=0x6D514A0296000000+(4*m+d)*65536,capacity=(64,12)[m],ids=ids)
            assert state['step']<65536 and state['calls']-state['rejected']==len(ids)*DRAWS
            streams=set(range(meta['seed0'],meta['seed0']+state['step']))
            assert not (subsequences & streams) and min(streams)>2**32
            subsequences|=streams
            rec={key:state[key] for key in ('calls','rejected','step','meta')}
            rec['batch_plan']=state.get('batch_plan',[0,64,64])
            rec['hist']={}
            assert set(state['rows'])==set(ids)
            for i in ids:
                x=np.asarray(state['rows'][i])
                assert x.shape==(DRAWS,k) and np.isin(x,[0,1]).all()
                for j,t in edges[int(i)]['coarse'].items():
                    assert (x[:,int(j)]==t).all()
                rec['hist'][i]=counts.pack(x)
            data[domain][name]=rec
    return data


def conditional_test(h,group,logg,rng,reps=REPS):
    """Test R independent of X given membership. Permute source labels
    inside each membership stratum. Keep repeats and preserve margins.
    The classification log score is fixed before seeing these draws.
    """
    r,x=np.nonzero(h)
    repeats=h[r,x]
    r=np.repeat(r,repeats)
    x=np.repeat(x,repeats)
    assert len(r)==h.sum() and len(x)==len(r)
    sets=group[x]
    delta=np.zeros(reps)
    active=0
    n=0
    for label in np.unique(sets):
        slots=np.flatnonzero(sets==label)
        labels=r[slots]
        plans=x[slots]
        if len(np.unique(labels))<2 or len(np.unique(plans))<2:
            continue
        active+=1
        n+=len(slots)
        original=logg[labels,plans].sum()
        for lo in range(0,reps,1024):
            size=min(1024,reps-lo)
            random=rng.permuted(np.broadcast_to(labels,(size,len(labels))),axis=1)
            delta[lo:lo+size]+=logg[random,plans].sum(1)-original
    # Include ties and the unpermuted score. The small tolerance is conservative.
    p=(1+int((delta>=-1e-9).sum()))/(reps+1)
    return dict(p=p,adjusted=min(1.,FAMILY*p),active_groups=active,
                swappable_draws=n,improvement=float(-delta.mean()/len(x)))


def evaluate(train,test,legal,x,rng):
    assert train.shape==test.shape==legal.shape
    assert not train[~legal].any() and not test[~legal].any()
    assert np.all(test.sum(1)==DRAWS)
    # Define both predictors over the whole legal support before scoring.
    present=legal.any(0)
    train,test,legal,x=train[:,present],test[:,present],legal[:,present],x[present]
    g=origin.classifier(train,legal,x,maxiter=10000)
    sets,groups,_=partition(legal)
    masked_train=collapse(train,groups,len(sets))
    masked_test=collapse(test,groups,len(sets))
    gb=origin.classifier(masked_train,sets.T,sets.astype(float),maxiter=10000)
    h,gap=origin.maxentropy(test,legal)
    hb,gapb=origin.maxentropy(masked_test,sets.T)
    assert max(gap,gapb,abs(h-hb))<1e-9
    def result(t,l,mask,ent):
        n=int(t.sum())
        col=t.sum(0)>0
        assert np.max(np.abs((np.exp(l[:,col])*mask[:,col]).sum(0)-1))<1e-10
        value=float(ent+(l*t).sum()/n)
        # Feasible maximum entropy lower bound, not the dual upper bound.
        loge=n*value
        return dict(score=value,log_e=loge,p_bound=math.exp(-max(0.,loge)),
                    adjusted_bound=math.exp(min(0.,math.log(FAMILY)-loge)))
    return dict(n=int(test.sum()),max_gap=max(gap,gapb,abs(h-hb)),
                full=result(test,g,legal,h),membership=result(masked_test,gb,sets.T,hb),
                within=conditional_test(test,groups,g,rng))


def evaluate_all(data,protocol):
    archived=json.loads(gzip.decompress(counts.FILE.read_bytes()))
    result=dict(family=FAMILY,alpha=ALPHA,repetitions=REPS,seed=SEED,draws=DRAWS,settings={})
    records=[]
    used=set()
    for d,domain in enumerate(paired.DOMAINS):
        edges,_,keep,_=paired.protocol(protocol/domain)
        ids=list(map(str,np.flatnonzero(keep)))
        k=len(paired.read(protocol/domain/'attrs_selected.json'))
        x=origin.states(k)
        legal=np.ones((len(ids),len(x)),bool)
        for j,i in enumerate(ids):
            for f,t in edges[int(i)]['coarse'].items():
                legal[j]&=x[:,int(f)]==t
        result['settings'][domain]={}
        for m,name in enumerate(MODELS):
            log=data[domain][name]
            archive=archived[domain][name]
            initial=(64,12)[m]
            schedule=[12,12,48] if m==1 and d==0 else [0,initial,48 if m else initial]
            assert log['batch_plan']==schedule
            seed0=0x6D514A0296000000+(4*m+d)*65536
            assert log['meta']==dict(domain=domain,model=name,n=DRAWS,seed0=seed0,capacity=initial,ids=ids)
            assert set(log['hist'])==set(ids) and 0<log['step']<65536
            streams=set(range(seed0,seed0+log['step']))
            assert min(streams)>2**32 and not used.intersection(streams)
            used|=streams
            assert 0<=log['rejected'] and log['calls']<=sum(schedule[1] if j<schedule[0] else schedule[2] for j in range(log['step']))
            train=np.array([counts.unpack(archive['test'][i],k) for i in ids])
            test=np.array([counts.unpack(log['hist'][i],k) for i in ids])
            assert train.min()>=0 and np.all(train.sum(1)==(1000 if d==0 else 500))
            assert log['calls']-log['rejected']==DRAWS*len(ids)
            output={key:log[key] for key in ('calls','rejected','step')}
            output['teacher']=evaluate(train,test,legal,x,np.random.default_rng([SEED,d,m,1]))
            # A matched negative control with a known compatible generator.
            rng=np.random.default_rng([SEED,d,m,2])
            mass=counts.unpack(archive['fit'],k)+1./len(x)
            laws=legal*mass
            laws/=laws.sum(1,keepdims=True)
            h1=np.array([rng.multinomial(int(train[0].sum()),p) for p in laws])
            h2=np.array([rng.multinomial(DRAWS,p) for p in laws])
            output['control']=evaluate(h1,h2,legal,x,np.random.default_rng([SEED,d,m,3]))
            result['settings'][domain][name]=output
            records.append(output)
            print(domain,name,output['teacher'],flush=True)
    assert len(records)*3==FAMILY
    result['summary']={k:sum(r[k] for r in records) for k in ('calls','rejected')}
    for arm in ('teacher','control'):
        s=[r[arm] for r in records]
        result['summary'][arm]=dict(
            n=sum(r['n'] for r in s),
            full=float(np.mean([r['full']['score'] for r in s])),
            membership=float(np.mean([r['membership']['score'] for r in s])),
            full_reject=sum(r['full']['adjusted_bound']<=ALPHA for r in s),
            membership_reject=sum(r['membership']['adjusted_bound']<=ALPHA for r in s),
            within_reject=sum(r['within']['adjusted']<=ALPHA for r in s),
            max_adjusted_bound=max(r[k]['adjusted_bound'] for r in s for k in ('full','membership')),
            max_gap=max(r['max_gap'] for r in s))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=Path(__file__).resolve().parents[1]/'code/protocol')
    p.add_argument('--extract',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.extract:
        records=extract(args.extract,args.protocol)
    else:
        records=json.loads(gzip.decompress(FILE.read_bytes()))
    answer=evaluate_all(records,args.protocol)
    if args.extract:
        save(FILE,gzip.compress(json.dumps(records,allow_nan=False).encode(),mtime=0))
    save(args.output,(json.dumps(answer,indent=2,allow_nan=False)+'\n').encode())
    print(answer['summary'])
