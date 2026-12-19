"""Fixed-prior paths for the interactive plan comparison and figure.

For every prior in {0, .01, ..., 1}, evaluate mean conditional KL from both
experts exactly on fitting and unseen requests. Maximize over experts within
each fit, then average over paired seeds, planners and domains.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import compromise as c
import numpy as np
import paired
import radius
import trees

FILE=Path(__file__).with_name('prior_path_scores.json.gz')
WEIGHTS=np.arange(101)/100.


def risks(a,b,u,v,z):
    t=np.log(b)-np.log(a)
    result=[]
    for i,w in enumerate(WEIGHTS):
        if i==0:
            da=np.zeros_like(z[0])
            db=(v*t).sum(0)-z.mean(0)
        elif i==100:
            da=z.mean(0)-(u*t).sum(0)
            db=np.zeros_like(z[0])
        else:
            l=np.log(w)-np.log(1.-w)
            da=np.logaddexp(0.,z+l).mean(0)-(u*np.logaddexp(0.,t+l)).sum(0)
            db=np.logaddexp(0.,-z-l).mean(0)-(v*np.logaddexp(0.,-t-l)).sum(0)
        result.append(np.stack((da,db),axis=-1))
    return np.array(result)


def solve(job):
    fits,protocol,d,m=job
    edges,val,keep,_=paired.protocol(protocol/d)
    k=len(paired.read(protocol/d/'attrs_selected.json'))
    n=(50 if m=='qwen3-8b' else 150) if d=='celeba' else 25
    cap=paired.read(protocol/d/'capacity.json')['selected_C']
    a,b=c.fitted_laws(fits,d,m,trees.states(k),len(val)*n,cap)
    parents=[trees.key(e['coarse']) for e,ok in zip(edges,keep) if ok]
    data={}
    for which,req in [('fit',sorted(val)),('test',parents)]:
        u,v,z=c.average_laws(a,b,np.arange(1<<k),req)
        data[which]=risks(a,b,u,v,z).tolist()
    return d,m,data


def extract(fits,protocol,workers):
    data={d:{} for d in paired.DOMAINS}
    jobs=[(fits,protocol,d,m) for d in paired.DOMAINS for m in paired.LLMS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for d,m,item in pool.map(solve,jobs):
            data[d][m]=item
    return data


def summarize(data,protocol):
    base=radius.unpack(c.FILE)['domains']
    center=radius.unpack(radius.FILE)
    out={}
    for stage in ['fit','test']:
        rows=[]
        for d in paired.DOMAINS:
            _,val,keep,_=paired.protocol(protocol/d)
            assert base[d]['requests']==len(val) and base[d]['ids']==np.flatnonzero(keep).tolist()
            for m in paired.LLMS:
                r=np.array(data[d][m][stage])
                assert r.shape==(101,5,2) and np.isfinite(r).all() and r.min()>=-1.e-11
                assert np.diff(r[:,:,0],axis=0).min()>-1.e-11
                assert np.diff(r[:,:,1],axis=0).max()<1.e-11
                comp=np.array(base[d]['models'][m][stage+'_risks'])
                c.close(r[50],comp[0,:,:2])
                if stage=='fit':
                    price=np.array([j['from_a'] for j in center[d]['models'][m]['fits']])
                    best=r.max(2).min(0)
                    assert np.all(best+1.e-10>=comp[1,:,:2].max(1))
                    assert np.all(comp[1,:,:2].max(1)>=price-1.e-10)
                rows.append(r)
        raw=np.concatenate(rows,axis=1)
        path=np.column_stack([WEIGHTS,raw.mean(1),raw.max(2).mean(1)])
        out[stage]=dict(path=path.tolist(),min_index=int(np.argmin(path[:,-1])))
    return dict(columns=['prior','from_conditional','from_pooled','larger'],**out)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fits',type=Path)
    cli.add_argument('--protocol',type=Path,default=c.PROTOCOL)
    cli.add_argument('--workers',type=int,choices=range(1,5),default=2)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    rows=extract(args.fits,args.protocol,args.workers) if args.fits else radius.unpack(FILE)
    result=summarize(rows,args.protocol)
    if args.fits:
        c.write(FILE,gzip.compress(json.dumps(rows,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    c.write(args.output,(json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
    for k in ('fit','test'):
        print(k,result[k]['path'][result[k]['min_index']])
