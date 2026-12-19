"""Compatible information radius under block permutations, on CPU.

python analysis/orbit_center.py --output orbit_center.json

No external records or fitted weights are needed. A signature gives the
number of fixed ones and fixed zeros in each block. Each such row represents
all named requests in that orbit, equally weighted within the orbit. Its
weight in rho is the TOTAL orbit weight. Both experts tie their Bernoulli
parameters within each block in every component. By convexity, averaging
state logits over the group does not increase either mean forward KL.

The conditional count kernel M[s,h] is the fraction of plans at counts h
satisfying a given named request of type s. Conditional on h and that request,
the expert and center share the uniform completion kernel. Thus the count
problem is lossless. Fit and scoring use finite sums, with no random samples.
The separate sampling check exercises an exact conditional generator.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
from channel import save


def _logchoose(n, k):
    return np.where((k >= 0) & (k <= n),
                    gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1), -np.inf)


def _normalized(z):
    return z-logsumexp(z)


def _mixture(weights, probs, dims):
    pi, p = np.asarray(weights, float), np.asarray(probs, float)
    if (pi.ndim != 1 or not pi.size or p.shape != (len(pi), dims) or
            not np.isfinite(pi).all() or not (pi > 0).all() or not ((p > 0)&(p < 1)).all()):
        raise ValueError("Positive mixture weights and interior component probabilities required")
    return pi/pi.sum(), p


class Orbits:
    """Plans are consecutive blocks. The last count varies fastest."""
    def __init__(self, sizes):
        sizes = np.asarray(sizes)
        if sizes.ndim != 1 or sizes.size == 0 or sizes.dtype.kind not in "iu" or sizes.min() < 1:
            raise ValueError("Expected positive integer block sizes")
        self.sizes = sizes.astype(int)
        self.k = int(sizes.sum())
        self.blocks = np.split(np.arange(self.k), self.sizes.cumsum()[:-1])
        self.shape = tuple(self.sizes+1)
        self.h = np.indices(self.shape).reshape(len(sizes), -1).T
        self.log_size = _logchoose(self.sizes, self.h).sum(1)

    def mixture(self, weights, probs):
        """Log masses of the count orbits, not log mass per plan."""
        pi, p = _mixture(weights, probs, len(self.sizes))
        base = np.log(pi)+np.log1p(-p) @ self.sizes
        logits = np.log(p)-np.log1p(-p)
        return _normalized(self.log_size+logsumexp(self.h @ logits.T+base, axis=1))

    def kernel(self, signature):
        """Log P(request | counts) for any arrangement in the orbit."""
        s = np.asarray(signature)
        if (s.shape != (len(self.sizes), 2) or s.dtype.kind not in "iu" or
                s.min() < 0 or (s.sum(1)>self.sizes).any()):
            raise ValueError("Expected pairs (#ones, #zeros) within block sizes")
        u, v = s.T
        if s.sum() == 1:
            j = int(np.argmax(u+v))
            count = self.h[:, j] if u[j] else self.sizes[j]-self.h[:, j]
            with np.errstate(divide="ignore"):
                return np.log(count/self.sizes[j])
        return _logchoose(self.sizes-u-v, self.h-u).sum(1)-self.log_size

    def singles(self):
        """All 2K named singleton requests, equal probability per request."""
        sig = np.zeros((2*len(self.sizes),len(self.sizes),2), int)
        for j in range(len(self.sizes)):
            sig[2*j,j,1] = sig[2*j+1,j,0] = 1
        return sig, np.repeat(self.sizes,2)/(2*self.k)


class Center:
    def __init__(self, grid, logq, stats):
        self.grid, self.logq, self.stats = grid, logq, stats

    def logmass(self, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.grid.k or not np.isin(x, [0, 1]).all():
            raise ValueError("Expected complete binary rows")
        idx = np.ravel_multi_index([x[:, b].sum(1, dtype=int) for b in self.grid.blocks], self.grid.shape)
        return self.logq[idx]-self.grid.log_size[idx]

    def conditional(self, request):
        """Return count probabilities and log mass for a named request."""
        x = np.asarray(request)
        if x.shape != (self.grid.k,) or not np.isin(x, [-1,0,1]).all():
            raise ValueError("Use -1 for unset bits, 0 or 1 for fixed bits")
        sig = [[np.sum(x[b]==1), np.sum(x[b]==0)] for b in self.grid.blocks]
        score = self.logq+self.grid.kernel(sig)
        logz = logsumexp(score)
        return np.exp(score-logz), float(logz)

    def sample(self, request, n=1, seed=0):
        """Draw counts and choose uniform subsets of the free coordinates."""
        p, _ = self.conditional(request)
        rng = np.random.default_rng(seed)
        h = self.grid.h[rng.choice(len(p), size=n, p=p)]
        r = np.asarray(request)
        out = np.tile((r==1).astype(np.int8), (n,1))
        for j, b in enumerate(self.grid.blocks):
            open_bits = b[r[b]<0]
            for row, number in zip(out, h[:, j]-(r[b]==1).sum()):
                row[rng.choice(open_bits, size=int(number), replace=False)] = 1
        return out


def _certificate(logp, rho, mu):
    """Feasible row/column coupling for a lower bound on the weighted KL.

    For any feasible gamma, the weighted objective minus D(gamma || P_q)
    is independent of q. This cancellation uses the SAME count kernel M
    in P_q; discarding the nonbinary factors would change the bound.
    """
    ref = rho[:,None]*np.exp(logp)
    sums = ref.sum(0)
    if np.any((sums == 0) & (mu > 1.e-300)):
        raise ArithmeticError("Lost a non-negligible count column")
    joint = ref*np.divide(mu, sums, out=np.zeros_like(mu), where=sums > 0)
    # Correct row residuals along a maximum-weight spanning forest of
    # shared allowed columns. Each transfer leaves all column masses intact.
    edges = []
    for i in range(len(rho)):
        for j in range(i):
            cap = np.minimum(joint[i], joint[j])
            t = int(cap.argmax())
            if cap[t] > 0:
                edges.append((cap[t], i, j, t))
    tree = [[] for _ in rho]
    group = np.arange(len(rho))
    for _, i, j, t in sorted(edges, reverse=True):
        if group[i] != group[j]:
            tree[i].append((j,t))
            tree[j].append((i,t))
            group[group == group[j]] = group[i]
    for root in np.unique(group):
        used = {root}
        moves = []
        queue = [root]
        for i in queue:
            for j,t in tree[i]:
                if j not in used:
                    used.add(j)
                    moves.append((i,j,t))
                    queue.append(j)
        for i,j,t in reversed(moves):
            delta = rho[j]-joint[j].sum()
            joint[i,t] -= delta
            joint[j,t] += delta
    positive = joint > 0
    row = np.abs(joint.sum(1)-rho).sum()
    col = np.abs(joint.sum(0)-mu).sum()
    if np.any(joint<0.) or row > 2.e-12 or col > 2.e-12:
        raise ArithmeticError("Expected a feasible nonnegative coupling")
    kl = joint[positive] @ np.log(joint[positive]/ref[positive])
    if not -1.e-12 < kl < 1.e-9:
        raise ArithmeticError("Unexpected coupling divergence")
    return dict(row_l1=float(row), column_l1=float(col), kl=float(kl))


def solve(grid, logf, logg, signatures=None, rho=None):
    """Minimize the larger workload KL over all positive joint laws.

    Non-singleton workloads supply the signature rows and their total masses.
    All counts must be covered. Connected support ensures uniqueness; otherwise
    relative normalizations of disconnected components are not identified.
    """
    if signatures is None:
        signatures, default = grid.singles()
        if rho is None:
            rho = default
    if rho is None:
        raise ValueError("Provide total request orbit masses")
    rho = np.asarray(rho, float)
    if rho.shape != (len(signatures),) or not np.isfinite(rho).all() or rho.min() <= 0:
        raise ValueError("Expected one positive weight per signature")
    rho = rho/rho.sum()
    kernel = np.stack([grid.kernel(s) for s in signatures])
    if not np.isfinite(kernel).any(0).all():
        raise ValueError("Workload does not cover all count orbits")
    m = np.exp(kernel)
    log_rho = np.log(rho)
    logf, logg = _normalized(logf), _normalized(logg)
    for law in (logf,logg):
        if law.shape != grid.log_size.shape or not np.isfinite(law).all():
            raise ValueError("Full support on all count orbits required")

    def summarize(logq):
        # Normalizers of named requests and the induced log count marginal.
        z = logsumexp(kernel+logq, axis=1)
        logmu = logq+logsumexp(kernel+(log_rho-z)[:,None], axis=0)
        return z, _normalized(logmu)

    zf, lf = summarize(logf)
    zg, lg = summarize(logg)
    u, v = np.exp(lf), np.exp(lg)
    ca = u @ logf - rho @ zf
    cb = v @ logg - rho @ zg
    iters = 0
    logq = _normalized(np.logaddexp(logf,logg))

    def gap(w):
        # Fit the row and column marginals of diag(r) M diag(q). Use log
        # masses for tails even when their normalized double rounds to zero.
        nonlocal logq, iters
        logmu = np.logaddexp(np.log(w)+lf, np.log1p(-w)+lg)
        mu = np.exp(logmu)
        z = m @ np.exp(logq)
        direct = z.min() > 1.e-100 and m.max(0).min() > 1.e-100
        if direct:
            for _ in range(10000):
                iters += 1
                den = (rho/z) @ m
                new = m @ (mu/den)
                if np.abs(new/z-1.).max() < 1.e-13:
                    logq = _normalized(logmu-np.log(den))
                    break
                z = new
            else:
                raise ArithmeticError("Count scaling failed")
        else:
            # Entire named requests can be below the floating-point range.
            z = logsumexp(kernel+logq, axis=1)
            for _ in range(10000):
                iters += 1
                den = logsumexp(kernel+(log_rho-z)[:,None], axis=0)
                logq = logmu-den
                new = logsumexp(kernel+logq, axis=1)
                if np.abs(new-z).max() < 2.e-12:
                    logq = _normalized(logq)
                    break
                z = new
            else:
                raise ArithmeticError("Logarithmic count scaling failed")
        return ca-cb-(u-v) @ logq

    # At w=0 and 1 the second and first experts themselves are optimal.
    def derivative(w):
        if w == 0.:
            return max(0., ca-cb-(u-v) @ logg)
        if w == 1.:
            return min(0., ca-cb-(u-v) @ logf)
        return gap(w)

    w = .5 if abs(gap(.5)) < 1.e-12 else brentq(derivative, 0., 1., xtol=1.e-13)
    if not 0. < w < 1.:
        raise ArithmeticError("Expected an interior crossing")
    gap(w)
    zq = logsumexp(kernel+logq, axis=1)
    logp = kernel+logq-zq[:,None]
    cert = _certificate(logp, rho, w*u+(1.-w)*v)
    # Compute the two risks directly from the orbitwise conditional laws.
    def risk(logx, zx):
        ratio = (logx-logq)[None,:]-(zx-zq)[:,None]
        return float(rho @ (np.exp(kernel+logx-zx[:,None])*ratio).sum(1))

    ra, rb = risk(logf,zf), risk(logg,zg)
    upper = max(ra,rb)
    error = upper-(w*ra+(1.-w)*rb)+max(0., cert["kl"])
    if abs(ra-rb) > 1.e-9 or error > 1.e-9:
        raise ArithmeticError("Radius check failed")
    cert.update(counts=len(logq), signatures=len(rho), iterations=iters,
                weight=float(w), from_f=ra, from_g=rb, worst=upper, gap=error,
                min_log_orbit=float(logq.min()))
    return Center(grid, logq, cert)


# Fixed synthetic controls. Use the first column for the one-block case.
def example(blocks):
    shared = [[.12,.72],[.40,.18],[.80,.55]]
    return (([.50,.26,.09,.15], np.array(shared+[[.66,.37]])[:,:blocks]),
            ([.09,.21,.42,.28], np.array(shared+[[.26,.76]])[:,:blocks]))


def check():
    """Compare a nontrivial two-block workload to independent named-bit code."""
    import radius
    sizes = [3,4]
    grid = Orbits(sizes)
    k = grid.k
    x = ((np.arange(1 << k)[:,None] >> np.arange(k)) & 1).astype(np.int8)
    f, g = example(2)
    def full(expert):
        pi, p = expert
        y = np.repeat(p, sizes, axis=1)
        return np.prod(np.where(x[:,None,:], y, 1.-y), axis=2) @ pi
    a, b = full(f), full(g)
    # Singleton requests plus two complete orbits of compound requests.
    requests = [((i,j),) for i in range(k) for j in (0,1)]
    requests += [((i,1),(j,0)) for i in range(3) for j in range(3) if i != j]
    requests += [((i,0),(j,1)) for i in range(3) for j in range(3,7)]
    sig, _ = grid.singles()
    sig = np.concatenate((sig,np.array([[[1,1],[0,0]],[[0,1],[1,0]]])))
    rho = [3,3,4,4,6,12]
    center = solve(grid,grid.mixture(*f),grid.mixture(*g),sig,rho)
    baseline, ref = radius.Workload(k, requests).solve(a,b)
    q = np.exp(center.logmass(x))
    diff = .5*abs(baseline-q).sum()
    risk_error = abs(center.stats["worst"]-max(ref["from_a"],ref["from_b"]))
    if max(diff,risk_error) > 1.e-8:
        raise ArithmeticError("Named-bit comparison failed")

    # Verify the count proposal followed by uniform free-site choices for
    # all possible named constraints, including fully fixed states.
    maximum = 0.
    for values in product((-1,0,1), repeat=k):
        r = np.asarray(values)
        p, logz = center.conditional(r)
        mask = (r>=0)
        ok = (x[:,mask]==r[mask]).all(1)
        ids = np.ravel_multi_index([x[ok][:,t].sum(1) for t in grid.blocks], grid.shape)
        counts = np.bincount(ids, minlength=len(p))
        reconstructed = p[ids]/counts[ids]
        expected = q[ok]/q[ok].sum()
        maximum = max(maximum, abs(np.exp(logz)-q[ok].sum()), .5*abs(reconstructed-expected).sum())
    if maximum > 1.e-11:
        raise ArithmeticError("Conditional identities failed")
    return dict(dimensions=k, named_requests=len(requests), named_constraints=3**k,
                joint_tv=diff, worst_error=risk_error, conditional_error=maximum,
                **center.stats)


def benchmark(sizes=(128,256,1024), repeats=3):
    results = []
    for k in sizes:
        for blocks in (1,2):
            sizes_b = [k] if blocks == 1 else [k//2, k-k//2]
            f, g = example(blocks)
            r = np.full(k, -1, dtype=np.int8)
            r[::4] = np.arange(len(r[::4]))%2
            mask = r>=0
            fit_times, draw_times = [], []
            for rep in range(repeats):
                start = perf_counter()
                grid = Orbits(sizes_b)
                center = solve(grid, grid.mixture(*f), grid.mixture(*g))
                fit_times.append(perf_counter()-start)
                start = perf_counter()
                sample = center.sample(r, n=256, seed=753+rep)
                draw_times.append(perf_counter()-start)
                assert np.all(sample[:,mask]==r[mask])
            fit_seconds, draw_seconds = np.median(fit_times), np.median(draw_times)
            # Exercise log-space conditioning on a complete rare state.
            extreme = np.ones(k, dtype=np.int8)
            p, lp = center.conditional(extreme)
            assert p[-1] == 1. and np.isfinite(lp)
            np.testing.assert_allclose(lp,center.logmass(extreme[None,:])[0],atol=1.e-10,rtol=0)
            results.append(dict(bits=k, blocks=sizes_b, named_requests=2*k,
                                fit_seconds=fit_seconds, draw_256_seconds=draw_seconds,
                                fit_times=fit_times, draw_times=draw_times,
                                **center.stats))
    return dict(control="Synthetic Bernoulli mixtures with four components",
                units="Mean forward KL in nats, median wall times in seconds",
                repeats=repeats, threads=1,
                workload="All singleton settings with equal weight per named request",
                small=check(), results=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--sizes",type=int,nargs="+",default=[128,256,1024])
    cli.add_argument("--repeats",type=int,default=3)
    args = cli.parse_args()
    if min(args.sizes) < 2:
        cli.error("Each benchmark needs at least two bits")
    if args.repeats < 1:
        cli.error("Use a positive number of repeats")
    result = json.dumps(benchmark(args.sizes, args.repeats), indent=2, allow_nan=False)
    if args.output:
        save(args.output, (result+"\n").encode())
    else:
        print(result)
