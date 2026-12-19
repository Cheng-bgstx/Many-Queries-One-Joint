"""Cross fixed plan-sampling uniforms and five refits with three renderer panels.

python analysis/crossed_routes.py --root ROOT --prior REVISION_RUN --out NEW
python analysis/crossed_routes.py --out NEW --merge  # after residual rendering

Each arm and edge gets 750 different random draws. Reuse across cases
in one panel is intentional. No outputs are used to route the plans.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import paired
import seed_routes as sr


def seed(di,r,b):
    return int(np.random.default_rng([sr.BASE,3,di,r,b]).integers(2**62))


def check(x,route,old,new,extra,r):
    prev=route>=0
    assert (sr.PANEL[old[route[prev],1]//500]==r).all()
    assert np.array_equal(old[route[prev],0],x[prev])
    assert np.array_equal(np.r_[new,extra][-route[~prev]-1],x[~prev])
    keys=route.copy()
    keys[prev]=old[route[prev],1]
    assert np.all(np.diff(np.sort(keys.reshape(-1,x.shape[-1]*3),axis=1),axis=1)>0)
    if len(extra):
        assert np.array_equal(np.unique(-route[route<-len(new)]-1-len(new)),np.arange(len(extra)))


def use(x,bank,k,di,r,new):
    perm=np.random.default_rng([sr.BASE,1,r,di])
    available=np.flatnonzero(sr.PANEL[bank[:,1]//500]==r)
    pool=[[] for _ in range(2**k)]
    extra=[]
    # Prefer fresh draws, then all available archive draws of the exact plan.
    for j,c in enumerate(new):
        pool[c].append(-j-1)
    for j in perm.permutation(available):
        pool[bank[j,0]].append(int(j))
    count=np.array(list(map(len,pool)))
    links=np.empty_like(x)
    width=x.shape[-1]*3
    for req,ref in zip(x.reshape(-1,width),links.reshape(-1,width)):
        seen=set()
        order={}
        for pos in np.argsort(count[req],kind='stable'):
            c=int(req[pos])
            opt=pool[c]
            j=order.get(c,0)
            while j<len(opt) and opt[j]>=0 and int(bank[opt[j],1]) in seen:
                j+=1
            if j==len(opt):
                extra.append(c)
                opt.append(-len(new)-len(extra))
            u=opt[j]
            if u>=0:seen.add(int(bank[u,1]))
            ref[pos]=u
            order[c]=j+1
    return links,np.asarray(extra,dtype=np.int32)


def prep(job):
    root,prior,out,d,n=job
    di=paired.DOMAINS.index(d)
    f=out/'panels'
    with np.load(f/f'{d}_fitplans.npz') as fit:
        ids=fit['ids']
        x=fit['plans'][...,:n].copy()
    k,ii,orig,bank=sr.load(root,prior,d)
    assert np.array_equal(ii,ids) and x.shape==(5,len(ids),3,3,3,n)
    assert np.isin(x,np.arange(2**k)).all()
    obj=dict(ids=ids,n=n,k=k)
    refs=[]
    with np.load(f/f'{d}_routes.npz') as z:
        assert np.array_equal(z['x'],orig)
        for r in range(sr.REPS):
            new=z[f'new{r}']
            links,extra=use(x,bank,k,di,r,new)
            check(x,links,bank,new,extra,r)
            print(d,'panel',r,'n',n,'additional unique draws',len(extra),
                  'additional uses',np.count_nonzero(links<-len(new)),flush=True)
            refs.append(np.unique(links[links>=0]))
            obj[f'route{r}']=links
            obj[f'new{r}']=extra
    selected=np.unique(np.concatenate(refs))
    for r in range(sr.REPS):
        route=obj[f'route{r}']
        route[route>=0]=np.searchsorted(selected,route[route>=0])
    sr.put(f/f'{d}_extra.npz',bank=bank[selected],**obj)


def fresh(folder,d,r,new,ids,seedfn):
    y=np.empty_like(new)
    di=paired.DOMAINS.index(d)
    for b in range(0,len(new),sr.BLOCK):
        with np.load(folder/d/f'seed{r}_row{b:06d}.npz') as f:
            n=min(len(new)-b,sr.BLOCK)
            key=seedfn(di,r,b)
            assert int(f['seed'])==key and key not in ids
            ids.add(key)
            assert np.array_equal(f['codes'],new[b:b+n])
            y[b:b+n]=f['decoded']
    return y


def merge(out):
    seeds={int(np.random.default_rng([i,s,7]).integers(2**62)) for i in range(64) for s in range(3)}
    f=out/'panels'
    for d in paired.DOMAINS:
        with np.load(f/f'{d}_fitplans.npz') as p, np.load(f/f'{d}_extra.npz') as e, \
                np.load(f/f'{d}_routes.npz') as orig,np.load(f/f'{d}.npz') as expansion:
            ids=p['ids']
            assert all(np.array_equal(ids,z['ids']) for z in (e,orig,expansion))
            bank=e['bank']
            n=int(e['n'])
            k=int(e['k'])
            x=p['plans'][...,:n]
            decoded=np.empty((5,3,len(ids),3,4,3,n,k),np.uint8)
            decoded[:,:,:,:,0]=expansion['decoded'][:,:,:,0,:,:n]
            for r in range(sr.REPS):
                new=orig[f'new{r}']
                other=e[f'new{r}']
                route=e[f'route{r}']
                check(x,route,bank,new,other,r)
                imgs=np.r_[fresh(out/'render',d,r,new,seeds,sr.seed),
                           fresh(out/'extra',d,r,other,seeds,seed)]
                prev=route>=0
                ans=np.empty_like(x)
                ans[prev]=bank[route[prev],2]
                ans[~prev]=imgs[-route[~prev]-1]
                for j in range(5):
                    decoded[j,r,:,:,1:]=sr.bits(ans[j],k)
            sr.put(f/f'{d}_crossed.npz',ids=ids,decoded=decoded)
            print('Crossed arms',d,decoded.shape,flush=True)
    print('Distinct generator IDs',len(seeds))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ['root','prior','out']: p.add_argument('--'+a,type=Path,required=a=='out')
    p.add_argument('--domain',choices=paired.DOMAINS)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--n',type=int,default=250)
    p.add_argument('--merge',action='store_true')
    args=p.parse_args()
    if args.merge:merge(args.out)
    else:
        domains=[args.domain] if args.domain else paired.DOMAINS
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(prep,[(args.root,args.prior,args.out,d,args.n) for d in domains]))
