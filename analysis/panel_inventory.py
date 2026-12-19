"""Count distinct renderer inputs and expose reuse in the two seed studies.

--extract NEW reads the routes and validates every plan and noise assignment.
This counts the design and does not require the image models. The separate
merge commands require complete rendered blocks and check all generator IDs.
The offline release includes only domain-level and schedule-level counts.
"""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import seed_routes as sr
import crossed_routes as cr
from channel import save

FILE=Path(__file__).with_name("panel_inventory.json.gz")


def keys(bank):
    # One domain and channel per bank. Key components are plan and noise row.
    return bank[:, 0].astype(np.int64)*100000+bank[:, 1]


def extract(path):
    rows=[]
    for di,d in enumerate(sr.paired.DOMAINS):
        folder=path/"panels"
        with np.load(folder/f"{d}_routes.npz") as z, np.load(folder/f"{d}_extra.npz") as e, \
                np.load(folder/f"{d}_fitplans.npz") as p:
            ids=z["ids"]
            assert np.array_equal(ids,p["ids"]) and np.array_equal(ids,e["ids"])
            assert int(e["n"])==sr.N
            bank,other=z["bank"],e["bank"]
            x,ref=z["x"],p["plans"]
            assert x.shape==(len(ids),3,4,3,sr.N)
            assert ref.shape==(5,len(ids),3,3,3,sr.N)
            for h in range(sr.REPS):
                a,b=z[f"route{h}"],e[f"route{h}"]
                fresh,added=z[f"new{h}"],e[f"new{h}"]
                sr.validate(x,bank,a,fresh,h)
                cr.check(ref,b,other,fresh,added,h)
                assert a.shape==x.shape and b.shape==ref.shape
                # Expansion is copied from the fixed panel without refitting.
                base=a[:,:,0]
                pos0=np.unique(a[a>=0])
                pos1=np.unique(b[b>=0])
                old0=bank[pos0]
                old1=other[pos1]
                ka,kb=keys(old0),keys(old1)
                common,u,v=np.intersect1d(ka,kb,return_indices=True)
                assert np.array_equal(old0[u],old1[v])
                retained=int(np.count_nonzero(a>=0))
                arch=int(np.count_nonzero(b>=0)+5*np.count_nonzero(base>=0))
                used=int(np.count_nonzero(b < -len(fresh)))
                rows.append(dict(domain=d,schedule=h,pairs=len(ids),
                    fixed_positions=int(a.size),fixed_archive=retained,
                    fixed_unique_archive=len(ka),fixed_new=int(a.size-retained),
                    fixed_unique_new=len(fresh),new_prefix=int(a[...,:sr.PREFIX].size),
                    crossed_positions=int(b.size+5*base.size),
                    crossed_archive=arch,crossed_additional=used,
                    crossed_from_fixed=int(b.size+5*base.size-arch-used),
                    crossed_unique_additional=len(added),
                    unique_archive_either=len(ka)+len(kb)-len(common)))
    return rows


def replay(rows,protocol):
    old={int(np.random.default_rng([i,s,7]).integers(2**62))
         for i in range(64) for s in range(3)}
    assert len(old)==192 and len(rows)==12
    ids=set(old)
    totals={}
    for di,d in enumerate(sr.paired.DOMAINS):
        _,_,keep,_=sr.paired.protocol(protocol/d)
        for h in range(sr.REPS):
            [r]=[t for t in rows if (t["domain"],t["schedule"])==(d,h)]
            assert np.count_nonzero(sr.PANEL==h)==64 and r["pairs"]==keep.sum()
            nf,na=r["fixed_unique_new"],r["crossed_unique_additional"]
            for key,n in [(sr.seed,nf),(cr.seed,na)]:
                for block in range(0,n,sr.BLOCK):
                    sid=key(di,h,block)
                    assert sid not in ids
                    ids.add(sid)
            size=3*r["pairs"]*4*3*sr.N
            assert r["fixed_positions"]==r["fixed_archive"]+r["fixed_new"]==size
            assert r["new_prefix"]==size//sr.N*sr.PREFIX
            assert r["new_prefix"]<=r["fixed_new"] and nf<=r["fixed_new"]
            assert r["fixed_unique_archive"]<=r["fixed_archive"]
            assert r["fixed_unique_archive"]<=r["unique_archive_either"]
            assert na<=r["crossed_additional"]
            assert r["crossed_positions"]==5*size==sum(r["crossed_"+k] for k in
                    ("archive","additional","from_fixed"))
            for k,v in r.items():
                if k not in ("pairs","domain","schedule"):
                    totals[k]=totals.get(k,0)+v
    totals["unique_new_either"]=totals["fixed_unique_new"]+totals["crossed_unique_additional"]
    totals["unique_inputs_either"]=totals["unique_new_either"]+totals["unique_archive_either"]
    return dict(legacy_generators=len(old),new_generators=len(ids)-len(old),
                counts=totals,design=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract",type=Path)
    p.add_argument("--protocol",type=Path,default=sr.PROTOCOL)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    data=extract(args.extract) if args.extract else json.loads(gzip.decompress(FILE.read_bytes()))
    summary=replay(data,args.protocol)
    if args.extract:
        save(FILE,gzip.compress(json.dumps(data).encode(),mtime=0))
    save(args.output,(json.dumps(summary,indent=2)+"\n").encode())
    print(summary["counts"])
