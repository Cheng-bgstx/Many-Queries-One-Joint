"""Compare SDXL-Turbo expansion, pooled and conditional plans at equal budgets.

python analysis/crossrender.py --n 250 --protocol code/protocol --output out.json
python analysis/crossrender.py --n 225 --extract ROOT --pooled POOLED --output out.json

--n 25 retains the original first 25 images and score format. --n 250 uses
positions [0,250), including that pilot. --n 225 uses only [25,250). Each
window has a separate gzip archive. Offline replay needs only NumPy, paired.py,
channel.py and the corresponding compressed scores. ROOT is the archived
experiment root. POOLED contains the three additional domains' decoded streams.

For n > 25, synced_all_domains joins repeated edge IDs across all four domains,
as well as edges sharing any request. Each resample weights domains equally
and keeps the three teachers and three arms together. The 225 and 250 windows
overlap and are not independent replications. All intervals condition on the
collected plans, renders, fitted systems and empirical target.
"""
import argparse
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
import time
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import paired
from channel import cells, histogram, inner, distances, save

N=25
WINDOWS={25:slice(0,25), 225:slice(25,250), 250:slice(0,250)}
FILE=Path(__file__).with_name('crossrender_scores.json.gz')
KEYS=('teacher','target','ex','lock','s2','fid')
ARMS=('pooled','conditional','expansion')
S=('coarse','mix1','mix2')
SEED=20261212
CONTRASTS=(('conditional_minus_pooled',1,0),('conditional_minus_expansion',1,2),
           ('pooled_minus_expansion',0,2))


def score_file(n):
    return FILE if n==N else FILE.with_name(f'crossrender_scores_{n}.json.gz')


def pack(records,n):
    payload=records
    if n!=N:
        win=WINDOWS[n]
        payload=dict(n=n,window=[win.start,win.stop],arms=ARMS,metrics=KEYS,domains=records)
    return gzip.compress(json.dumps(payload,allow_nan=False).encode(),mtime=0)


def unpack(blob,n):
    payload=json.loads(gzip.decompress(blob))
    if n==N:
        return payload
    win=WINDOWS[n]
    assert payload['n']==n and payload['window']==[win.start,win.stop]
    assert tuple(payload['arms'])==ARMS and tuple(payload['metrics'])==KEYS
    return payload['domains']


def check_plans(x,rv,e):
    for j,v in e['coarse'].items():
        assert (x[:,:,int(j)]==v).all()
    np.testing.assert_array_equal(x[1:,:,e['refinement_factor']],rv)


def arm_data(folder,extra,model,edge,arm,old,n=N,*,with_plans=False):
    win=WINDOWS[n]
    i=edge['id']
    name=f'edge{i:03d}.npz'
    if arm=='pooled' and not old:
        with np.load(extra/model/name) as z:
            p,rv,x=(z[k][:,win] for k in ('plans','branches','decoded'))
        if x.shape[1]!=n:
            raise ValueError(f"{extra/model/name} has not reached position {win.stop}")
    else:
        which=model+dict(pooled='-pooled_dist',conditional='_dist',expansion='_expand')[arm]
        with np.load(folder/f'plans_{which}.npz') as z:
            p=np.stack([z[f'e{i}_{s}'][win] for s in S])
            rv=np.stack([z[f'e{i}_rv{j}'][win] for j in (1,2)])
        with np.load(folder/f'img_sdxl-turbo_{which}'/name) as z:
            x=np.stack([z[f'dec_{s}'][win] for s in S])
    assert p.shape[:2]==(3,n) and rv.shape==(2,n)
    assert np.isin(x,[0,1]).all() and np.isin(p,[0,1]).all() and p.shape==x.shape
    check_plans(p,rv,edge)
    if with_plans:
        return x.astype(np.int16),rv,p
    return x.astype(np.int16),rv


def compare(images,target,triples,edge,n=N):
    cols,values=zip(*[(int(k),v) for k,v in edge['coarse'].items()])
    omit=(triples!=edge['refinement_factor']).all(axis=1)
    ans=[]
    y=cells(images[-1][0],triples)
    hy=histogram(y)
    for arm in images:
        x=cells(arm[0],triples)
        hx=histogram(x)
        teacher,tgt=distances(n,inner(hx,hx),inner(hy,hy),inner(hx,hy),
                               float((x==y).mean()),inner(hx,target),inner(target,target))
        ex,raw,null,_,s2,lock,fid=paired.metrics(arm,triples,omit,target,cols,values)
        assert abs(ex-(raw-null))<1e-12
        # Independent algebraic check using row-matched corrections.
        d=hx-hy
        expected=(n*(d*d).sum(1).mean()-2*(x!=y).mean())/(n-1)
        assert abs(teacher-expected)<1e-12
        assert abs(tgt-((np.square(hx-target).sum(1).mean())-(1-inner(hx,hx))/(n-1)))<1e-12
        ans.append([teacher,tgt,ex,lock,s2,fid])
    assert abs(ans[-1][0])<1e-12
    return ans


def extract_domain(d,root,extra,protocol,n=N):
    manifest=protocol/d
    edges,_,keep,groups=paired.protocol(manifest)
    old=d=='celeba'
    folder=root/'repro'/('results_v2' if old else 'results_v2_'+d)
    assert paired.read(folder/'edges_test.json')==edges
    assert paired.read(folder/'edges_validation.json')==paired.read(manifest/'edges_validation.json')
    attrs=paired.read(manifest/'attrs_selected.json')
    assert attrs==paired.read(root/'repro'/('runs_v2' if old else 'runs_v2_'+d)/'attrs_selected.json')
    train=paired.train(root,d,attrs)
    ids=np.where(keep)[0].tolist()
    out=dict(ids=ids,replayed_bits=0,changed_bits=0,scores=[])
    if not old:
        for model in paired.LLMS:
            with np.load(extra/d/model/'replay.npz') as replay:
                assert int(replay['edge'])==ids[0]
                with np.load(folder/f'img_sdxl-turbo_{model}_dist'/f'edge{ids[0]:03d}.npz') as ref:
                    # Only the 25-image pilot was replayed, even for the later window.
                    check=replay['decoded']
                    assert check.shape==(N,len(attrs))
                    diff=check!=ref['dec_coarse'][:N]
                    out['replayed_bits']+=int(diff.size)
                    out['changed_bits']+=int(diff.sum())
            with np.load(extra/d/model/'pooled_fit.npz') as fit:
                assert int(fit['steps'])==4000 and int(fit['seed'])==0
                assert int(fit['capacity'])==paired.read(manifest/'capacity.json')['selected_C']
    for i in ids:
        e=edges[i]
        fields=[int(j) for j in e['coarse']]
        triples=np.array(list(combinations(sorted(set(range(len(attrs)))-set(fields)),3)))
        matched=train[(train[:,fields]==list(e['coarse'].values())).all(axis=1)]
        assert len(matched)==e['support']
        assert abs(matched[:,e['refinement_factor']].mean()-e['q_r1'])<1.e-12
        target=sum(len(x)*histogram(cells(x,triples)) for x in np.array_split(matched,1+len(matched)//2048))/len(matched)
        scores=[]
        # The second branch stream starts after the full original budget.
        budget=500 if old else 250
        rng=np.random.default_rng([i,99])
        branch=np.stack([rng.random(budget)<e['q_r1'] for _ in (1,2)])[:,WINDOWS[n]]
        for m in paired.LLMS:
            streams=[]
            for a in ARMS:
                vals,rv=arm_data(folder,extra/d,m,e,a,old,n)
                assert vals.shape==(3,n,len(attrs))
                np.testing.assert_array_equal(rv,branch)
                streams.append(vals)
            scores.append(compare(streams,target,triples,e,n))
        out['scores'].append(scores)
    print(d,len(ids),'x',len(paired.LLMS),'request pairs scored',flush=True)
    return out


def report(avg,draws,adjust=False,extended=False,families=()):
    ans={arm:dict(zip(KEYS,v.tolist())) for arm,v in zip(ARMS,avg)}
    for name,i,j in CONTRASTS:
        delta=avg[i]-avg[j]
        z=draws[:,i]-draws[:,j]
        ans[name]={k:paired.ci(v,col) for k,v,col in zip(KEYS,delta,z.T)}
        if adjust and (i,j)==(1,0):
            ans['adjusted']={k:paired.ci(v,col,.05/len(KEYS)) for k,v,col in zip(KEYS,delta,z.T)}
        for family in families:
            ans.setdefault(f'bonf{family}',{})[name]={
                k:paired.ci(v,col,.05/family) for k,v,col in zip(KEYS,delta,z.T)}
    if extended:
        ans['levels']={arm:{k:paired.ci(v,col) for k,v,col in zip(KEYS,avg[i],draws[:,i].T)}
                       for i,arm in enumerate(ARMS)}
    return ans


def synchronized(rows,mean,extended=False,primary=False,*,summarize=None):
    """Share bootstrap counts across domains that reuse a rendering seed.

    The same edge ID reuses diffusion and branch seeds. Also join
    distinct IDs if their retained pairs share a request within any domain.
    Each replicate weights the included domains equally despite different subsets.
    """
    ids=np.unique(np.concatenate([idx for idx,_,_ in rows]))
    group=np.arange(ids.max()+1)
    for idx,local,_ in rows:
        for label in np.unique(local):
            members=idx[local==label]
            if len(members)>1:
                group[np.isin(group,group[members])]=group[members[0]]
    groups=np.unique(group[ids])
    n=len(groups)
    rng=np.random.default_rng(SEED)
    draws=rng.multinomial(n,np.full(n,1/n),size=paired.B)
    total=np.zeros((paired.B,mean.size))
    for idx,_,scores in rows:
        w=draws[:,np.searchsorted(groups,group[idx])]
        counts=w.sum(1,keepdims=True)
        assert (counts>0).all()
        total+=(w/counts)@scores.reshape(len(idx),-1)
    replicates=total.reshape(paired.B,*mean.shape)/len(rows)
    if summarize is None:
        result=report(mean,replicates,adjust=not primary,extended=extended,
                      families=(18,36,54) if primary else ())
    else:
        result=summarize(mean,replicates)
    result.update(distinct_ids=len(ids),groups=n)
    return result


def estimate(records,protocol,budget=N):
    extended=budget!=N
    assert budget in WINDOWS
    rng=np.random.default_rng(SEED)
    out=dict(n=budget,arms=ARMS,metrics=KEYS,domains={},settings={},replicates=paired.B,
             seed=SEED,changed_bits=0,replayed_bits=0,new_pooled_draws=0)
    means=[]; samples=[]; synced=[]
    for d in paired.DOMAINS:
        _,_,keep,g=paired.protocol(protocol/d)
        data=records[d]
        assert data['ids']==np.where(keep)[0].tolist()
        for k in ('changed_bits','replayed_bits'):
            out[k]+=data[k]
        if d!='celeba':out['new_pooled_draws']+=int(keep.sum())*budget*3*len(paired.LLMS)
        x=np.asarray(data['scores'])
        assert x.shape==(keep.sum(),3,3,len(KEYS)) and np.isfinite(x).all()
        assert np.all(np.abs(x[:,:,2,0])<1e-12)
        assert np.all((0<=x[:,:,:,3])&(x[:,:,:,3]<=1))
        assert np.allclose(x[:,:,:,3]*budget,np.round(x[:,:,:,3]*budget))
        groups,inv=np.unique(g[keep],return_inverse=True)
        n=len(groups)
        w=rng.multinomial(n,np.full(n,1/n),size=paired.B)[:,inv]
        w=w/w.sum(1,keepdims=True)
        out['settings'][d]={}
        for j,m in enumerate(paired.LLMS):
            draw=(w@x[:,j].reshape(len(x),-1)).reshape(paired.B,3,len(KEYS))
            out['settings'][d][m]=report(x[:,j].mean(0),draw,extended=extended,
                                         families=(12,) if extended else ())
        avg=x.mean(1)
        synced.append((np.flatnonzero(keep),g[keep],avg))
        draw=(w@avg.reshape(len(x),-1)).reshape(paired.B,3,len(KEYS))
        out['domains'][d]=report(avg.mean(0),draw,extended=extended)
        means.append(avg.mean(0))
        samples.append(draw)
    assert out['new_pooled_draws']==145*3*3*budget and out['replayed_bits']==3000
    out['new_domains']=report(np.mean(means[1:],0),np.mean(samples[1:],0),True,extended)
    out['all_domains']=report(np.mean(means,0),np.mean(samples,0),extended=extended)
    out['synced_domains']=synchronized(synced[1:],np.mean(means[1:],0),extended)
    if extended:
        win=WINDOWS[budget]
        out['window']=[win.start,win.stop]
        out['pilot_included']=win.start==0
        out['additional_pooled_draws']=145*3*3*(win.stop-N)
        out['synced_all_domains']=synchronized(synced,np.mean(means,0),True,True)
        out['interpretation']=dict(
            window='Zero-based positions [start, stop) in each stream of all arms. Windows overlap.',
            teacher='Paired squared distance to expansion on coarse decoded triples',
            target='Corrected squared distance to empirical labels on coarse decoded triples',
            ex='Target ExLCI on decoded triples',lock='All requested coarse bits recovered',
            s2='Squared discrepancy between coarse and target-weighted mixtures',
            fid='Triple TV of coarse decodings to the empirical target',
            levels='Arm estimates and pointwise 95% intervals. All contrasts use first arm minus second.',
            synced_all_domains='Equal means over teachers and domains. Shared request and edge-ID clusters.',
            synced_domains='Same procedure for CUB, SUN and AwA2 only',
            all_domains='Sensitivity with independent resampling across domains',
            new_domains='Sensitivity with independent resampling across CUB, SUN and AwA2',
            adjusted='Three additional domains, six conditional minus pooled endpoints within this window',
            bonf12='One contrast and metric over the twelve settings in this window',
            bonf18='All four domains, three contrasts by six metrics in this window',
            bonf36='All four domains, all eighteen contrasts across both enlarged windows',
            bonf54='Two windows of the three-arm study and eighteen center contrasts at the full common budget',
            new_pooled_draws='Pooled renders included from the three additional domains',
            additional_pooled_draws='Pooled renders beyond the initial 25 from the three additional domains')
    return out


def write(path,blob):
    for i in range(60):
        try:
            save(path,blob)
            return
        except OSError as e:
            if e.errno not in (28,122) or i==59:raise
            time.sleep(2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=Path(__file__).resolve().parents[1]/'code/protocol')
    p.add_argument('--extract',type=Path)
    p.add_argument('--pooled',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--n',type=int,choices=tuple(WINDOWS),default=N,
                   help='Common window. 25 is [0,25), 225 is [25,250), 250 is [0,250).')
    args=p.parse_args()
    path=score_file(args.n)
    if args.extract:
        if not args.pooled:p.error('--extract also needs --pooled')
        recs={d:extract_domain(d,args.extract,args.pooled,args.protocol,args.n) for d in paired.DOMAINS}
        report_data=estimate(recs,args.protocol,args.n)
        blob=pack(recs,args.n)
        if not path.is_file() or path.read_bytes()!=blob:
            write(path,blob)
    else:
        report_data=estimate(unpack(path.read_bytes(),args.n),args.protocol,args.n)
    write(args.output,(json.dumps(report_data,indent=2,allow_nan=False)+'\n').encode())
