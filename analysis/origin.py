"""Can the observed plan identify its source beyond what compatibility allows?

All data come from the held-out parents in planner_counts.json.gz.
The source classifier is a diagnostic. No evaluated joint is trained here.
"""
import argparse, gzip, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, xlogy
from scipy.sparse.csgraph import connected_components
from paired import DOMAINS, LLMS, read, protocol
from trees import states
import counts

ROOT = Path(__file__).resolve().parents[1] / 'code/protocol'
SEED = 20261212


def split(hist, rng):
    # Uniformly split the multiset of records for each prompt, without replacement.
    first = np.zeros_like(hist)
    for j, row in enumerate(hist):
        ids = np.flatnonzero(row)
        assert row.sum() % 2 == 0
        first[j,ids] = rng.multivariate_hypergeometric(row[ids], int(row.sum()//2))
    return first, hist-first


def logsoftmax(z, mask):
    z = np.where(mask, z, -np.inf)
    return np.where(mask, z - logsumexp(z, axis=0), 0.)


def classifier(hist, mask, X, maxiter=1000):
    # A request-specific intercept and one slope per signed attribute.
    design = np.column_stack((np.ones(len(X)), 2.*X-1))
    n = hist.shape[0]
    seen = hist.sum(0)>0
    train, legal, features = hist[:,seen], mask[:,seen], design[seen]
    c = train.sum(axis=0)
    shape = (n,design.shape[1])
    def fg(v):
        lp = logsoftmax(v.reshape(shape) @ features.T, legal)
        loss = -(lp*train).sum()+.5*(v@v)
        grad = (np.exp(lp)*legal*c-train) @ features
        return loss, grad.ravel()+v
    fit = minimize(fg,np.zeros(np.prod(shape)),jac=True,method='L-BFGS-B',
                   options={'ftol':1e-12,'gtol':1e-7,'maxiter':maxiter})
    if not fit.success:
        raise RuntimeError(fit.message)
    return logsoftmax(fit.x.reshape(shape) @ design.T,mask)


def conditional_entropy(h):
    c = h.sum(0)
    return (xlogy(c,c).sum() - xlogy(h,h).sum())/h.sum()


def maxentropy(hist, mask):
    """Bound max H(S|X) from both sides, including forced structural zeros.

    A column currently assigned to i may be reassigned to j when j is legal.
    Flow across different strongly connected components must vanish because
    the row totals are fixed and the condensation graph is acyclic.
    Row logits give a dual upper bound. An explicit feasible adjustment of
    the resulting assignments gives a lower bound, without assuming an
    optimizer reached an exact stationary point.
    """
    observed = hist.sum(0)>0
    h, A = hist[:,observed], mask[:,observed]
    n, total = len(h), h.sum()
    graph = ((h>0).astype(float) @ A.T)>0
    ncomp, group = connected_components(graph,directed=True,connection='strong')
    feasible = A & (group[:,None] == group[h.argmax(0)])
    assert np.all(feasible[h>0])
    c = h.sum(0)/total
    r = h.sum(1)/total
    def fg(v):
        z = np.where(feasible,v[:,None],-np.inf)
        zz = logsumexp(z,axis=0)
        return c@zz - r@v, np.exp(z-zz)@c-r
    fit = minimize(fg,np.zeros(n),jac=True,method='L-BFGS-B',
                   options={'ftol':1e-14,'gtol':1e-12,'maxiter':1000})
    # Newton polishing on one free gauge per component.
    v = fit.x
    for iteration in range(24):
        lp = logsoftmax(v[:,None],feasible)
        p = np.exp(lp)*feasible
        gamma = p*c
        residual = r-gamma.sum(1)
        if abs(residual).sum()<1e-13:
            break
        H = np.diag(gamma.sum(1))-gamma@p.T
        v = v + np.linalg.lstsq(H,residual,rcond=1e-14)[0]
    dual = fg(v)[0]
    # In each component, correct tiny row residuals along a maximum-weight
    # spanning tree of shared columns, preserving each column sum.
    moves = []
    for k in range(ncomp):
        nodes = np.flatnonzero(group==k)
        done = [nodes[0]]
        todo = list(nodes[1:])
        if not todo:
            continue
        weights = np.zeros((n,n))
        columns = np.zeros((n,n),int)
        for i in nodes:
            w = np.minimum(gamma[i],gamma[nodes])
            weights[i,nodes] = w.max(1)
            columns[i,nodes] = w.argmax(1)
        while todo:
            w = weights[np.ix_(done,todo)]
            a,b = np.unravel_index(w.argmax(),w.shape)
            i,j = done[a],todo.pop(b)
            assert weights[i,j]>0
            moves.append((i,j,columns[i,j]))
            done.append(j)
    for i,j,x in moves[::-1]:
        delta = r[j]-gamma[j].sum()
        gamma[j,x]+=delta
        gamma[i,x]-=delta
    assert np.all(gamma>=0) and not gamma[~A].any()
    assert np.abs(gamma.sum(0)-c).sum()<1e-12
    assert np.abs(gamma.sum(1)-r).sum()<1e-12
    lower = conditional_entropy(gamma)
    assert -1e-12 < dual-lower < 1e-9
    return lower, max(0.,dual-lower)


def origin(hist, mask, X, rng):
    assert not hist[~mask].any()
    assert np.all(hist.sum(1)==hist.sum(1)[0])
    left,right = split(hist,rng)
    rows=[]
    for train, test in ((left,right),(right,left)):
        logg = classifier(train,mask,X)
        h,gap = maxentropy(test,mask)
        entropy = conditional_entropy(test)
        ce = -(logg*test).sum()/test.sum()
        rows.append(dict(max_entropy=h,log_loss=ce,score=h-ce,
                         empirical_gap=h-entropy,dual_gap=gap))
    return dict(n=len(hist),draws=int(hist.sum(1)[0]),folds=rows,
                score=float(np.mean([row['score'] for row in rows])))


def run(folder):
    data = json.loads(gzip.decompress(counts.FILE.read_bytes()))
    results={}
    for d,domain in enumerate(DOMAINS):
        edges, _, keep, _ = protocol(folder/domain)
        ids = np.flatnonzero(keep)
        k = len(read(folder/domain/'attrs_selected.json'))
        X = states(k)
        legal = np.ones((len(ids),len(X)),bool)
        for j,i in enumerate(ids):
            for a,t in edges[i]['coarse'].items():
                legal[j] &= X[:,int(a)]==t
        parents = [frozenset((int(a),t) for a,t in edges[i]['coarse'].items()) for i in ids]
        maximal = np.array([not any(x<y for y in parents) for x in parents])
        order = {}
        for edge in edges:
            e = {int(a):t for a,t in edge['coarse'].items()}
            r = edge['refinement_factor']
            for u in [e,e|{r:0},e|{r:1}]:
                order.setdefault(frozenset(u.items()),len(order))
        shards = np.array([order[p]%2 for p in parents])
        results[domain]={}
        for m,model in enumerate(LLMS):
            rec = data[domain][model]
            hist = np.array([counts.unpack(rec['test'][str(i)],k) for i in ids])
            ok = hist.sum(0)>0
            rng = np.random.default_rng([SEED,d,m])
            teacher = origin(hist[:,ok],legal[:,ok],X[ok],rng)
            # Matched synthetic control sampled from a compatible distribution.
            # Its base law is the smoothed training histogram for this planner.
            law = counts.unpack(rec['fit'],k)+1./len(X)
            base = legal*law
            base /= base.sum(axis=1,keepdims=True)
            joint = np.array([rng.multinomial(teacher['draws'],p) for p in base])
            ok = joint.sum(0)>0
            control = origin(joint[:,ok],legal[:,ok],X[ok],rng)
            print(domain,model,teacher['score'],control['score'],flush=True)
            def subset(keep,rep):
                select = hist[keep].sum(0)>0
                return origin(hist[keep][:,select],legal[keep][:,select],X[select],
                              np.random.default_rng([SEED,d,m,rep]))
            result = dict(teacher=teacher,control=control,antichain=subset(maximal,1))
            if model=='qwen3-8b' and domain in ('celeba','awa2'):
                result['separate_shards']=[subset(shards==i,2+i) for i in (0,1)]
            results[domain][model] = result
    return results


def example():
    states3 = states(3)
    A = states3[:,:2].T==0
    a = A.astype(int)
    b = a.copy()
    b[:,[0,4]] = [[2,0],[0,2]]
    assert (a.sum(0)==b.sum(0)).all() and (a.sum(1)==b.sum(1)).all()
    for t,expected in [(a,0.),(b,.5*np.log(2))]:
        h,gap = maxentropy(t,A)
        assert abs(h-conditional_entropy(t)-expected)<1e-12


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--protocol',type=Path,default=ROOT)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    example()
    scores=run(args.protocol)
    from channel import save
    save(args.output, (json.dumps(scores,indent=2,allow_nan=False)+'\n').encode())
