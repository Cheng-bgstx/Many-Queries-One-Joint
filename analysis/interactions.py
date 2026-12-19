"""Matched order-three log-linear fits with exact conditional normalizers.

Only the released aggregate counts and protocol are needed for --refit.
--extract PROJECT also evaluates reference metrics using the benchmark labels.
Each model uses the same total-loss ridge penalty as the pairwise Ising model.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from itertools import combinations

import numpy as np
from paired import DOMAINS, LLMS, ci, protocol, read, train, weights
from channel import save
import grid
import counts
import trees
import ising

FILE = Path(__file__).with_name('interactions_scores.json.gz')
METRICS = ising.METRICS
TOL = 1.e-6


def walsh(values):
    """Unnormalized Walsh transform in little-endian binary subset order."""
    a = np.array(values, dtype=float, copy=True)
    step = 1
    while step < a.size:
        u = a.reshape(-1, 2, step)
        low = u[:, 0].copy()
        u[:, 0] += u[:, 1]
        u[:, 1] = low-u[:, 1]
        step *= 2
    return a


def subsets(k, order):
    return np.asarray([sum(1 << j for j in s)
                       for n in range(1, order+1)
                       for s in combinations(range(k), n)], dtype=int)


def mask_transform(requests, k):
    """A = B W for binary request indicators A and Walsh matrix W."""
    from scipy.sparse import csr_matrix
    indptr, indices, values = [0], [], []
    for key in requests:
        row = [(0,1.)]
        for i,v in key:
            row += [(j+(1 << i), (1-2*v)*a) for j,a in row]
        for j,a in row:
            indices.append(j)
            values.append(a/len(row))
        indptr.append(len(indices))
    return csr_matrix((values, indices, indptr),shape=(len(requests),1 << k))


class Objective:
    def __init__(self, raw, subsets, sizes, binary=None, transformed=None):
        self.raw, self.subsets, self.sizes = raw, subsets, sizes
        self.binary, self.transformed = binary, transformed
        self.n = raw.sum()
        assert self.n == sizes.sum()

    def expand(self, theta):
        v = np.zeros(len(self.raw))
        v[self.subsets] = theta
        return walsh(v)

    def evaluate(self, theta, direct=False):
        z = self.expand(theta)
        z -= z.max()
        mass = np.exp(z)
        if self.binary is None:
            norm = np.array([mass.sum()])
            grad_state = mass * (self.n/norm[0])
        else:
            if not direct:
                norm = self.transformed @ walsh(mass)
                # Near cancellation, compute every marginal by summing positive terms.
                direct = norm.min() < 1.e-6 * mass.sum()
            if direct:
                norm = self.binary @ mass
                mult = self.binary.T @ (self.sizes/norm)
            else:
                mult = walsh(self.transformed.T @ (self.sizes/norm))
            grad_state = mass * mult
        loss = self.sizes @ np.log(norm) - self.raw @ z + .5*(theta @ theta)
        gradient = walsh(grad_state - self.raw)[self.subsets] + theta
        return float(loss), gradient

    def polish(self, theta):
        """Damped Newton steps. Products of sign features use symmetric difference."""
        idx = self.subsets
        product = idx[:,None] ^ idx[None,:]
        if self.binary is not None:
            B = self.transformed
            used = np.unique(B.indices)
            compact = B[:,used]
            by_request = used[:,None] ^ idx[None,:]
        for _ in range(60):
            loss,g = self.evaluate(theta,direct=True)
            if np.linalg.norm(g) < TOL:
                return theta
            p = self.expand(theta)
            p = np.exp(p-p.max())
            p /= p.sum()
            wp = walsh(p)
            if self.binary is None:
                H = self.n*(wp[product]-np.outer(wp[idx],wp[idx]))
            else:
                A = self.binary
                z = A @ p
                first = compact @ wp[by_request]
                # Recompute rare conditional sums directly if cancellation matters.
                for j in np.flatnonzero(z<1.e-7):
                    restricted = np.zeros_like(p)
                    ok = A.indices[A.indptr[j]:A.indptr[j+1]]
                    restricted[ok] = p[ok]
                    first[j] = walsh(restricted)[idx]
                means = first/z[:,None]
                expected = p * (A.T @ (self.sizes/z))
                H = walsh(expected)[product] - means.T @ (means*self.sizes[:,None])
            H.flat[::len(idx)+1] += 1.
            dx = np.linalg.solve(H,-g)
            for j in range(40):
                trial = theta + dx*2.**(-j)
                new,h = self.evaluate(trial,direct=True)
                if new<=loss+1.e-4*(g@dx)*2.**(-j)+1.e-13*abs(loss):
                    theta=trial
                    break
            else:
                raise ArithmeticError('Damped Newton line search failed')
        return theta

    def solve(self):
        from scipy.optimize import minimize
        def fg(theta):
            v,g=self.evaluate(theta)
            return v/self.n,g/self.n
        res = minimize(fg,np.zeros(len(self.subsets)),jac=True,method='L-BFGS-B',
                       options=dict(maxiter=240,ftol=2.e-14, gtol=1.e-10, maxcor=36))
        theta = self.polish(res.x)
        val,g = self.evaluate(theta,direct=True)
        norm = np.linalg.norm(g)
        if norm>=TOL or not np.isfinite(val):
            raise ArithmeticError(f'Gradient norm {norm}, loss {val}')
        z = self.expand(theta)
        prob = np.exp(z-z.max())
        prob /= prob.sum()
        assert min(prob)>0
        return prob, dict(parameters=theta.size, gradient_norm=float(norm),
                          loss=val, iterations=int(res.nit))


def test_small():
    k = 6
    rng = np.random.default_rng(307)
    x = trees.states(k)
    keys = [((0,0),),((0,1), (2,1)),((4,0),(2,1),(1,1))]
    A, B = grid.incidence(x,keys),mask_transform(keys,k)
    power = subsets(k,3)
    phi = np.column_stack([np.prod(1-2*x[:,np.flatnonzero(x[w])],axis=1) for w in power])
    raw = np.asarray(A.sum(0)).ravel()
    sizes = np.asarray(A.sum(1)).ravel()
    v = rng.normal(0,.1,len(power))
    c = Objective(raw,power,sizes,A,B)
    np.testing.assert_allclose(c.expand(v),phi@v,atol=1.e-12)
    p = np.exp(phi@v)
    np.testing.assert_allclose(B @ walsh(p), A @ p,atol=1.e-12)
    direct,grad = ising.terms(v,phi,raw,A,sizes)
    val,g = c.evaluate(v)
    assert abs(val-direct)<1.e-10
    np.testing.assert_allclose(g,grad,atol=1.e-11)
    # Degree two must reproduce the independent implementation of the Ising fit.
    for cond in (False,True):
        sizes0 = sizes if cond else np.array([raw.sum()])
        design = A if cond else None
        ref = ising.fit(ising.features(x),raw,design,sizes0)[0]
        check = Objective(raw,subsets(k,2),sizes0,design,B).solve()[0]
        np.testing.assert_allclose(check,ref,atol=2.e-6,rtol=0)


def run(job):
    folder, root, domain, model = job
    edges, val, keep, _ = protocol(folder/domain)
    attrs = read(folder/domain/'attrs_selected.json')
    k = len(attrs)
    x = trees.states(k)
    power = subsets(k,3)
    rec = json.loads(gzip.decompress(counts.FILE.read_bytes()))[domain][model]
    raw = counts.unpack(rec['fit'],k)
    sizes = np.full(len(val),grid.budget(domain,model),float)
    A, B = grid.incidence(x,sorted(val)),mask_transform(sorted(val),k)
    # No scoring data enter either optimization.
    pool, dp = Objective(raw,power,np.array([raw.sum()])).solve()
    cond, dc = Objective(raw,power,sizes,A,B).solve()
    laws = np.column_stack([pool,cond])
    if root:
        target = train(root,domain,attrs)
        pop = np.bincount(target @ (1<<np.arange(k)),minlength=len(x))
    rows = []
    ids = np.flatnonzero(keep).tolist()
    for i in ids:
        e = edges[i]
        teacher = counts.unpack(rec['test'][str(i)],k)
        assert teacher.sum()==(1000 if domain=='celeba' else 500)
        s = counts.score(laws,x,e,teacher)
        if root:
            current = pop.copy()
            for j,v in trees.key(e['coarse']):
                current[x[:,j]!=v]=0
            assert current.sum()==e['support']
            assert abs((current @ x[:,e['refinement_factor']])/current.sum()-e['q_r1'])<1.e-12
            s=np.column_stack([s,counts.score(laws,x,e,current)[:,:2]])
        rows.append(s)
    rows = np.stack(rows)
    print(domain,model,'parameters',len(power),'iterations',dp['iterations'],dc['iterations'],
          'means',rows.mean(0).round(5).tolist(),flush=True)
    return domain,model,dict(ids=ids,diagnostics=dict(pooled=dp,conditional=dc),
                             pooled=rows[:,0].tolist(),conditional=rows[:,1].tolist())


def extract(folder,root,workers):
    jobs = [(folder,root,d,m) for d in DOMAINS for m in LLMS]
    out = {d:{} for d in DOMAINS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for d,m,v in pool.map(run,jobs):
            out[d][m]=v
    return out


def summary(records,folder,refits=None):
    ref = json.loads(gzip.decompress(ising.FILE.read_bytes()))
    out = {}
    for d in DOMAINS:
        _,_,keep,groups = protocol(folder/d)
        ids = np.flatnonzero(keep).tolist()
        assert ref[d]['ids']==ids
        k = len(read(folder/d/'attrs_selected.json'))
        W = weights(groups[keep])
        out[d] = {}
        for m in LLMS:
            block = records[d][m]
            assert block['ids']==ids
            result = dict(diagnostics=block['diagnostics'])
            rows={}
            for arm in ('pooled','conditional'):
                fit = block['diagnostics'][arm]
                assert fit['parameters']==len(subsets(k,3))
                assert fit['gradient_norm'] < TOL
                a = rows[arm] = np.asarray(block[arm])
                assert a.shape==(len(ids),len(METRICS)) and a.min()>=-1.e-12
                np.testing.assert_allclose(a[:,2]*a[:,3],a[:,4],atol=1.e-12,rtol=0)
                if refits:
                    np.testing.assert_allclose(a[:,:5],refits[d][m][arm],atol=1.e-6,rtol=0)
                base = np.asarray(ref[d]['models'][m][arm])
                rows[arm+'_vs_pairwise']=a-base
            rows['delta'] = rows['conditional'] - rows['pooled']
            for name,vals in rows.items():
                draws = W @ vals
                result[name]={key:ci(v.mean(),w) for key,v,w in zip(METRICS,vals.T,draws.T)}
                if name=='conditional_vs_pairwise':
                    result['simultaneous']={key:ci(v.mean(),w,.05/24)
                                            for key,v,w in zip(METRICS[:2],vals.T,draws.T)}
            out[d][m]=result
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path,default=grid.PROTOCOL)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=1)
    source=ap.add_mutually_exclusive_group()
    source.add_argument('--extract',type=Path)
    source.add_argument('--refit',action='store_true')
    args=ap.parse_args()
    if args.workers<1:
        ap.error('workers must be positive')
    if args.refit or args.extract:
        test_small()
    if args.extract:
        data=extract(args.protocol,args.extract,args.workers)
        summary(data,args.protocol)
        payload=json.dumps(data,allow_nan=False,separators=(',',':')).encode()
        save(FILE,gzip.compress(payload,mtime=0))
    fresh=extract(args.protocol,None,args.workers) if args.refit else None
    scores=summary(json.loads(gzip.decompress(FILE.read_bytes())),args.protocol,fresh)
    save(args.output,(json.dumps(scores,indent=2,allow_nan=False)+'\n').encode())
