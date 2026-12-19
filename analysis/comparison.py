"""Compare the saved full-budget joint fits with the same empirical teacher.
Run with --extract PROJECT_ROOT to rebuild per-pair scores from original fits.
Without --extract, replay the paper table using released scores.
"""
from itertools import combinations
from pathlib import Path
import argparse, json, gzip
import numpy as np
from theory_checks import tables,parameters,d,requests
from paired import protocol,read,LLMS,train,hist

from paired import weights, ci

FILE=Path(__file__).with_name("joint_scores.json.gz")

def logmass(lp,logits,records,cols):
    # Full mixture score in log space. First compress repetitions of a state.
    col=np.array(cols)
    unique,inv=np.unique(records[:,col],axis=0,return_inverse=True)
    offsets=lp-np.logaddexp(0,logits[:,col]).sum(axis=1)
    logq=np.logaddexp.reduce(unique@logits[:,col].T+offsets,axis=1)
    return logq[inv]

def extract(root):
    rs=root/'repro/results_v2'
    runs=root/'repro/runs_v2'
    edges,_,keep,group=protocol(rs)
    ix=np.where(keep)[0]
    attrs=read(runs/'attrs_selected.json')
    tr=train(root,'celeba',attrs)
    out={'ids':ix.tolist(),'models':{}}
    ref={}
    for i in ix:
        ev=requests(edges[i])[0]
        cols=np.array(list(combinations(sorted(set(range(len(attrs)))-ev.keys()),3)))
        x=tr[(tr[:,list(ev)]==list(ev.values())).all(1)]
        ref[i]=(cols,x,sum(hist(a,cols)*len(a) for a in np.array_split(x,1+len(x)//4096))/len(x))
    for m in LLMS:
        results={}
        with np.load(rs/f'llm_plans_{m}_test.npz') as z:
            y={tuple(sorted((int(k),v) for k,v in json.loads(key).items())):z[key] for key in z}
        for arm in ('conditional','pooled'):
            model=m+('-pooled' if arm=='pooled' else '')
            lp,theta=parameters(runs/f'mixture_{model}_distilled.npz')
            tabs=tables(lp,theta,edges)
            rows=[]
            for i in ix:
                w,p,neg,pos=tabs[i]
                cols,refx,refp=ref[i]
                t=y[tuple(sorted(requests(edges[i])[0].items()))]
                assert len(t)>=1000
                mask=list(requests(edges[i])[0])
                assert np.all(t[:1000,mask]==refx[0,mask])
                norm=logmass(lp,theta,refx[:1],mask)[0]
                nll=[float(norm-logmass(lp,theta,sample,list(range(len(attrs)))).mean()) for sample in (t[:1000],refx)]
                assert min(nll)>=0
                rows.append([d(p,hist(t[:1000],cols)),d(p,refp),abs(w-edges[i]['q_r1']),d(neg,pos),abs(w-edges[i]['q_r1'])*d(neg,pos),*nll])
            results[arm]=rows

        out['models'][m]=results
    with gzip.open(FILE,'wt') as fp:
        json.dump(out,fp,allow_nan=False)

def summarize(folder):
    _,_,keep,groups=protocol(folder)
    with gzip.open(FILE,'rt') as fp:
        data=json.load(fp)
    assert data['ids']==np.where(keep)[0].tolist()
    W=weights(groups[keep])
    out={'exact':{}}
    for m in LLMS:
        results={arm:np.array(data['models'][m][arm]) for arm in ('conditional','pooled')}
        for row in results.values():
            assert row.shape==(len(data['ids']),7)
            assert np.allclose(row[:,2]*row[:,3],row[:,4],rtol=1e-11)
        results['delta']=results['conditional']-results['pooled']
        out['exact'][m]={a:{k:ci(x.mean(),W@x) for k,x in zip(('teacher','fidelity','weight','separation','lci','teacher_nll','target_nll'),v.T)} for a,v in results.items()}
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',type=Path)
    parser.add_argument('--protocol',type=Path,default=Path(__file__).resolve().parents[1]/'code/protocol')
    parser.add_argument('--output',type=Path,default=Path('comparison.json'))
    args=parser.parse_args()
    if args.extract:
        extract(args.extract)
    out=summarize(args.protocol/'celeba')
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
