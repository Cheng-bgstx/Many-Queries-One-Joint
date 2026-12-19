"""Finite-workload compatible centers by stratified sampling on CPU.

F and G are positive Bernoulli mixtures. Requests are rows of -1 (open),
0 or 1. Any nonempty positive-weight workload is allowed. fit(..., n=m)
uses m draws per expert and fitting request. n=None enumerates small cubes.
balance() needs only the active coordinates for a supplied dual weight.
logmass(x) scores a single unnormalized joint when fitted logits are finite.

Every fitting draw belongs to the union of the training requests, so no
coverage test or search of the cube is needed for sampled fits. The source
problem lives on that union. Off it, use w F + (1-w) G as a positive extension
of the unnormalized joint, keeping the fitted mean-zero source logits.
The workload identifies neither this extension nor the relative masses of
disconnected components. Unseen conditionals can depend on these choices.

The fit minimizes a source cross-entropy on membership classes. For
mu_F = sum_s rho_s F_s, b_F(s|x) = rho_s F_s(x)/mu_F(x), and similarly G,
the dual at weight w is JS_w(mu_F,mu_G) plus the least weighted KL from the
two source posteriors to b_a(s|x) proportional to exp(a_s) on legal sources.
This follows by expanding the weighted joint KL under the marginal constraint
mu_w. On the covered union, q(x) is proportional to mu_w(x)/sum_{s legal}
exp(a_s).
Using soft posterior targets keeps observed allowed cells in the interior.
No population accuracy guarantee follows from an empirical optimum.
"""
import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.sparse import csr_matrix
from scipy.special import expit, logsumexp


class Mixture:
    def __init__(self, logits, log_pi):
        self.logits = np.asarray(logits, float)
        self.b = np.asarray(log_pi, float)
        if (self.logits.ndim != 2 or self.b.shape != (len(self.logits),) or
                not np.isfinite(self.logits).all() or not np.isfinite(self.b).all()):
            raise ValueError("Expected finite component logits and log weights")
        self.b = self.b-logsumexp(self.b)
        self.p = expit(self.logits)
        self.zero = -np.logaddexp(0., self.logits)
        self.one = -np.logaddexp(0., -self.logits)

    def restrict(self, keep):
        return Mixture(self.logits[:, keep], self.b)

    def parts(self, requests):
        return (requests == 1) @ self.one.T + (requests == 0) @ self.zero.T + self.b

    def logmass(self, x):
        # For complete binary plans only.
        return np.concatenate([logsumexp(y @ self.logits.T + (self.b+self.zero.sum(1)), axis=1)
            for y in np.array_split(x, max(1, int(np.ceil(len(x)*len(self.b)/1.e6))))])

    def sample(self, req, n, rng):
        lp = self.parts(req)
        cdf = np.cumsum(np.exp(lp-logsumexp(lp, axis=1)[:, None]), axis=1)
        ids = np.stack([np.searchsorted(row, rng.random(n)) for row in cdf])
        ids = np.minimum(ids, len(self.b)-1)
        out = np.empty((*ids.shape, self.p.shape[1]), np.int8)
        keys = ids.ravel()
        dest = out.reshape(len(keys), -1)
        for i in range(0, len(keys), 8192):
            k = keys[i:i+8192]
            dest[i:i+len(k)] = rng.random((len(k), self.p.shape[1])) < self.p[k]
        np.copyto(out, req[:, None, :], where=(req[:, None, :] >= 0))
        return out


def _mixture(obj):
    if isinstance(obj, Mixture):
        return obj
    return Mixture(np.asarray(obj.logs)-np.asarray(obj.logc), obj.b)


def _validate(req, k):
    arr = np.asarray(req)
    if arr.ndim != 2 or arr.shape[1] != k or not len(arr) or not np.isin(arr, [-1, 0, 1]).all():
        raise ValueError("Expected requests of shape (S,K) with entries -1,0,1")
    return arr.astype(np.int8)


def _simple_cover(req):
    """Sufficient: an empty row or two complementary one-bit rows."""
    known = req >= 0
    if not known.any(1).all():
        return True
    singles = req[known.sum(1) == 1]
    return ((singles == 0).any(0) & (singles == 1).any(0)).any()


def _cube(k):
    if k > 20:
        raise ValueError("Use sampling for more than 20 enumerated coordinates")
    return ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(np.int8)


def _rng(seed, stage, endpoint):
    # Train, denominator and numerator have disjoint stream keys even for
    # identical user seeds. Reusing a test seed pairs competing systems.
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stage, endpoint)))


class _Singles:
    """Membership products for one-bit requests in O(N ceil(K/8)) work."""
    def __init__(self, x, req):
        self.parts = []
        self.s = len(req)
        coords = (req >= 0).argmax(1)
        for i, code in enumerate(np.packbits(x, axis=1, bitorder="little").T):
            idx = np.flatnonzero(coords//8 == i)
            if not len(idx):
                continue
            j = coords[idx]
            lookup = ((np.arange(256)[:, None] >> (j % 8)) & 1) == req[idx, j]
            self.parts.append((idx, lookup.astype(float), code.copy()))
        self.n = len(x)

    def forward(self, a):
        y = np.zeros(self.n)
        for idx, table, codes in self.parts:
            y += (table @ a[idx])[codes]
        return y

    def reverse(self, y):
        result = np.empty(self.s)
        for idx, table, codes in self.parts:
            result[idx] = np.bincount(codes, weights=y, minlength=256) @ table
        return result


def _unique(rows):
    packed = np.ascontiguousarray(np.packbits(rows, axis=1))
    _, first, inv = np.unique(packed.view(f"V{packed.shape[1]}").ravel(),
                              return_index=True, return_inverse=True)
    return first, inv.reshape(-1)


def _mask(x, req):
    legal = np.ones((len(x), len(req)), bool)
    for i, r in enumerate(req):
        for j in np.flatnonzero(r >= 0):
            legal[:, i] &= x[:, j] == r[j]
    return legal


class _General:
    def __init__(self, legal):
        self.m = csr_matrix(legal, dtype=float)
        self.n = len(legal)

    def forward(self, a):
        return self.m @ a

    def reverse(self, y):
        return self.m.T @ y


def _operator(x, req, compress):
    if ((req >= 0).sum(1) == 1).all():
        active = (req >= 0).any(0)
        if compress and not active.all():
            keep, group = _unique(x[:, active])
            return _Singles(x[keep], req), group
        return _Singles(x, req), None
    legal = _mask(x, req)
    if compress:
        keep, group = _unique(legal)
        return _General(legal[keep]), group
    return _General(legal), None


def _logsum(op, a, extend=False):
    """Use unit A_F, A_G and D outside the union only at prediction time."""
    base = np.max(a)
    mass = op.forward(np.exp(a-base))
    if np.min(mass) > 0:
        return np.log(mass)+base
    # Extreme fitted logits can underflow even for covered states.
    # Check actual membership before treating zero as an empty sum.
    absent = op.forward(np.ones_like(a)) == 0
    if not extend or np.any((mass <= 0) != absent) or not np.isfinite(mass).all():
        raise FloatingPointError("Uncovered training state or source odds exceed float64 range")
    values = np.zeros_like(mass)
    values[~absent] = np.log(mass[~absent])+base
    return values


def _normalize(x):
    return np.exp(x-logsumexp(x))


def _average(group, y):
    return y if group is None else np.bincount(group, weights=y)


class _Source:
    """Fit b_a with soft targets aggregated by the set of legal sources."""
    def __init__(self, op, p, r, af, ag, polish):
        self.polish = polish
        self.op = op
        self.p, self.r = p, r

        def target(prob, logits):
            t = logits-logits.max()
            den = op.forward(np.exp(t))
            weights = np.exp(t)*op.reverse(prob/den)
            return weights, weights @ t - prob @ np.log(den)

        self.u, self.ca = target(p, af)
        self.v, self.cb = target(r, ag)
        self.a = .5*(af+ag)
        self.iterations = 0

    def solve(self, w):
        mass = w*self.p+(1.-w)*self.r
        target = w*self.u+(1.-w)*self.v
        if min(target) <= 0:
            raise ArithmeticError("A request has no sample support")
        scale = np.sqrt(target)
        def fg(x):
            t = x/scale
            t -= t.max()
            a = np.exp(t)
            den = self.op.forward(a)
            return (mass @ np.log(den)-target @ t,
                    (a*self.op.reverse(mass/den)-target)/scale)
        fit = minimize(fg, self.a*scale, jac=True, method="L-BFGS-B",
                       options={"gtol":1.e-11, "ftol":1.e-15, "maxiter":500})
        self.iterations += fit.nit
        self.a = fit.x/scale
        self.a -= self.a.mean()
        self.error = float(np.sum(np.abs(fit.jac)*scale))
        if not self.error < 2.e-6:
            raise ArithmeticError(f"Source residual {self.error}: {fit.message}")
        if self.polish and self.error > 2.e-12:
            # A Newton correction in the gauge orthogonal to sqrt(target).
            # Use incidence products, without forming the dense Hessian.
            from scipy.sparse.linalg import LinearOperator, cg
            for _ in range(3):
                a = np.exp(self.a-self.a.max())
                den = self.op.forward(a)
                current = a*self.op.reverse(mass/den)
                diff = target-current
                self.error = float(abs(diff).sum())
                if self.error < 2.e-12:
                    break
                root = np.sqrt(current)
                def hess(y):
                    tmp = self.op.forward(y*a/root)/den
                    return y-(a/root)*self.op.reverse(mass*tmp/den)+root*(root @ y)
                matrix = LinearOperator((len(a), len(a)), matvec=hess, dtype=float)
                step, flag = cg(matrix, diff/root, atol=2.e-13, maxiter=128)
                if flag or not np.isfinite(step).all() or abs(step/root).max()>1.:
                    break
                self.a += step/root
                self.a -= self.a.mean()
            a = np.exp(self.a-self.a.max())
            self.error = float(abs(a*self.op.reverse(mass/self.op.forward(a))-target).sum())
        den = _logsum(self.op, self.a)
        return np.array([self.ca+self.p @ den-self.u @ self.a,
                         self.cb+self.r @ den-self.v @ self.a])


class Center:
    """Store a single unnormalized density and the dual training diagnostics."""
    def __init__(self, f, g, req, rho, af, ag, logits, w, prior, stats):
        self.f, self.g, self.requests, self.rho = f, g, req, rho
        self.af, self.ag, self.a = af, ag, logits
        self.weight, self.prior, self.stats = float(w), prior, stats

    def _logmass(self, op, lf, lg):
        w = self.weight
        return (np.logaddexp(lf+np.log(w), lg+np.log1p(-w))-_logsum(op, self.a, extend=True))

    def logmass(self, x):
        """Unnormalized log score for rows of complete binary plans."""
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.requests.shape[1] or not np.isin(x, [0,1]).all():
            raise ValueError("Expected complete binary plans")
        out = np.empty(len(x))
        for i in range(0, len(x), 8192):
            y = x[i:i+8192]
            op, _ = _operator(y, self.requests, False)
            out[i:i+len(y)] = self._logmass(op, self.f.logmass(y)+_logsum(op, self.af, extend=True),
                                           self.g.logmass(y)+_logsum(op, self.ag, extend=True))
        return out


def _prior(lf, lg, zf, zg, p, r, rho, inv):
    """Minimize worst KL on the joint line. The share is the prior on G."""
    if inv is None:
        # Enumerated expectations over the two mixture marginals.
        constant = p @ lf - r @ lg - rho @ (zf-zg)
        def gap(t):
            return constant - (p-r) @ np.logaddexp(np.log1p(-t)+lf, np.log(t)+lg)
    else:
        # Self-normalize the mixture proposal separately within each request.
        delta = (lf-lg)[inv]-(zf-zg)[:, None]
        lp = -np.logaddexp(0., -delta)
        lr = -np.logaddexp(0., delta)
        lp -= logsumexp(lp, axis=1)[:, None]
        lr -= logsumexp(lr, axis=1)[:, None]
        x, y = np.exp(lp), np.exp(lr)
        constant = rho @ (x*lp-y*lr).sum(1)
        def gap(t):
            u = (np.log1p(-t)+zf)[:, None]
            v = (np.log(t)+zg)[:, None]
            lq = np.logaddexp(lp+u, lr+v)-np.logaddexp(u, v)
            return constant-rho @ ((x-y)*lq).sum(1)
    if abs(gap(.5)) < 1.e-13:
        return .5
    with np.errstate(divide="ignore"):
        return float(brentq(gap, 0., 1., xtol=1.e-12))


def _solve(f, g, requests, n, seed, rho, fixed):
    f, g = _mixture(f), _mixture(g)
    req = _validate(requests, f.p.shape[1])
    if g.p.shape[1] != f.p.shape[1]:
        raise ValueError("Experts must share dimensions")
    if rho is None:
        rho = np.ones(len(req))
    rho = np.asarray(rho, float)
    if rho.shape != (len(req),) or not np.isfinite(rho).all() or rho.min() <= 0:
        raise ValueError("Positive request weights required")
    rho = rho/rho.sum()
    zf, zg = [logsumexp(ex.parts(req), axis=1) for ex in (f,g)]
    af, ag = np.log(rho)-zf, np.log(rho)-zg
    if fixed is not None:
        active = (req >= 0).any(0)
        ff, gg, pattern = f.restrict(active), g.restrict(active), req[:, active]
    else:
        ff, gg, pattern = f, g, req
    if n is None:
        x = _cube(pattern.shape[1])
        # Uncovered states have zero mass under both training marginals.
        # Only exact enumeration needs to filter them, including balance().
        if not _simple_cover(pattern):
            member = np.concatenate([_mask(x[i:i+8192], pattern).any(1)
                                     for i in range(0, len(x), 8192)])
            x = x[member]
        rows = len(x)
        inv = None
    else:
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer or None")
        raw = np.concatenate([ex.sample(req, n, _rng(seed, 0, j))
                              for j, ex in enumerate((f, g))], axis=1)
        x = raw.reshape(-1, req.shape[1])
        rows = len(x)
        keep, inv = _unique(x)
        x = x[keep]
        inv = inv.reshape(len(req), 2*n)
        del raw
    op, group = _operator(x, pattern, True)
    lf, lg = ff.logmass(x), gg.logmass(x)
    sf, sg = _logsum(op, af), _logsum(op, ag)
    mf = lf + (sf if group is None else sf[group])
    mg = lg + (sg if group is None else sg[group])
    if n is None:
        p, r = _normalize(mf), _normalize(mg)
    else:
        proposal = np.bincount(inv.ravel(), weights=np.repeat(rho/(2*n), 2*n))
        # Importance ratios to the common proposal are bounded by two.
        base = np.log(proposal)-np.logaddexp(mf, mg)
        p, r = _normalize(base+mf), _normalize(base+mg)
    source = _Source(op, _average(group, p), _average(group, r), af, ag, n is None)
    if fixed is not None:
        source.solve(fixed)
        return Center(f,g,req,rho,af,ag,source.a,fixed,None,
                      dict(active=int(active.sum()), classes=op.n, source_residual=source.error))
    prior = _prior(lf, lg, zf, zg, p, r, rho, inv)
    # Envelope derivative of the empirical concave dual. Plan normalization
    # is separate for p and r, so differentiation introduces no correction.
    positive = (p+r)>0
    p, r = p[positive], r[positive]
    ca = p[p>0] @ np.log(p[p>0])
    cb = r[r>0] @ np.log(r[r>0])
    def risks(w):
        logt = np.log(w*p+(1.-w)*r)
        return source.solve(w)+[ca-p@logt, cb-r@logt]
    def diff(w):
        a, b = risks(w)
        return a-b
    if abs(diff(.5)) < 1.e-11:
        weight = .5
    else:
        weight = brentq(diff, .0001, .9999, xtol=1.e-10)
    a, b = risks(weight)
    if abs(a-b)>2.e-6:
        raise ArithmeticError("Empirical risks did not balance")
    stats = dict(rows=int(rows), unique=int(len(x)), classes=int(op.n), iterations=int(source.iterations),
                 source_residual=source.error, from_f=float(a), from_g=float(b),
                 weight=float(weight), prior=prior)
    return Center(f,g,req,rho,af,ag,source.a,weight,prior,stats)


def fit(f, g, requests, n=128, seed=0, rho=None):
    """Optimize the center and fitted joint prior. Use n=None for enumeration."""
    return _solve(f, g, requests, n, seed, rho, None)


def balance(f, g, requests, weight, rho=None):
    """Exact active-bit reduction at a given weight. JS still needs all bits."""
    if not 0 < weight < 1:
        raise ValueError("Use an interior dual weight")
    return _solve(f, g, requests, None, None, rho, weight)


def _same_experts(x, y):
    return np.array_equal(x.logits, y.logits) and np.array_equal(x.b, y.b)


def evaluate_many(centers, test, n=512, seed=1):
    """Paired evaluation. All centers share experts and the fitting workload.

    Each evaluated request has two new independent samples of n from each
    conditional expert. One estimates the unnormalized center mass using
    the equal mixture of conditional proposals. The other estimates the
    expected log ratios. Unbiasedness of the mass estimate does not extend
    to its logarithm. The SE is a first-order approximation, not a bound.
    """
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("Use at least two Monte Carlo draws per stratum")
    centers = list(centers)
    ref = centers[0]
    for c in centers[1:]:
        if not (np.array_equal(c.requests, ref.requests) and np.array_equal(c.rho, ref.rho)
                and _same_experts(c.f, ref.f) and _same_experts(c.g, ref.g)):
            raise ValueError("All centers need the same experts and workload")
    f, g = ref.f, ref.g
    test = _validate(test, f.p.shape[1])
    rng = [[_rng(seed, stage, arm) for arm in (0,1)] for stage in (1,2)]
    shape = (len(test), 3, 2)
    out = [dict(risks=np.empty(shape), se=np.empty(shape), log_mass=np.empty(len(test)),
                ess=np.empty(len(test)), rse=np.empty(len(test)), js=np.empty(len(test)),
                js_se=np.empty(len(test))) for _ in centers]
    step = max(1, 8192//(2*n))
    for start in range(0, len(test), step):
        block = slice(start, start+step)
        req = test[block]
        zf, zg = [logsumexp(ex.parts(req), axis=1)[:, None, None] for ex in (f,g)]
        def evaluate_block(streams):
            x = np.stack([ex.sample(req, n, stream) for ex, stream in zip((f,g), streams)], axis=1)
            x = x.reshape(-1, x.shape[-1])
            op, _ = _operator(x, ref.requests, False)
            lf, lg = f.logmass(x), g.logmass(x)
            mh, mk = lf+_logsum(op, ref.af, extend=True), lg+_logsum(op, ref.ag, extend=True)
            scores = [c._logmass(op, mh, mk).reshape(len(req), 2, n) for c in centers]
            return lf.reshape(len(req),2,n), lg.reshape(len(req),2,n), scores

        lf, lg, den = evaluate_block(rng[0])
        proposal = np.logaddexp(lf-zf, lg-zg)-np.log(2.)
        for record, q in zip(out, den):
            lw = q-proposal
            logm = logsumexp(lw, axis=(1,2))-np.log(2*n)
            w = np.exp(lw-logm[:, None, None])
            record["log_mass"][block] = logm
            record["ess"][block] = 1./np.mean(w*w, axis=(1,2))
            record["rse"][block] = np.sqrt(np.var(w, axis=2, ddof=1).sum(1)/(4*n))

        lf, lg, num = evaluate_block(rng[1])
        teacher = np.stack([(lf-zf)[:,0], (lg-zg)[:,1]], axis=1)
        def blend(t):
            x, y = np.log1p(-t), np.log(t)
            return np.logaddexp(x+lf, y+lg)-np.logaddexp(x+zf, y+zg)
        half = blend(.5)
        # Equal weights after conditioning, distinct from the half-prior joint.
        js_values = teacher-np.logaddexp(lf-zf, lg-zg)+np.log(2.)
        for c, record, q in zip(centers, out, num):
            record["js"][block] = js_values.mean(axis=(1,2))
            record["js_se"][block] = np.sqrt(js_values.var(2, ddof=1).sum(1)/(4*n))
            # A fixed-weight balance() call has no optimized line prior.
            prior = blend(c.prior) if c.prior is not None else np.full_like(half, np.nan)
            logp = q-record["log_mass"][block, None, None]
            delta = teacher[:, None] - np.stack([half, prior, logp], axis=1)
            record["risks"][block] = delta.mean(3)
            variance = delta.var(3, ddof=1)/n
            variance[:,2] += record["rse"][block, None]**2
            record["se"][block] = np.sqrt(variance)
    return out


def evaluate(center, test, n=512, seed=1):
    """Output per request. Risks and SEs index half/prior/center, then F/G."""
    return evaluate_many([center], test, n=n, seed=seed)[0]


def _bound(log_h, log_d, starts, optional):
    # For each mask group choose one allowed assignment, or zero contribution
    # if that mask lacks patterns. Outward padding is for floating point.
    h = log_h.astype(np.longdouble)
    d = log_d.astype(np.longdouble)
    lo, hi = np.min(h-d), np.max(h-d)
    if not optional.all():
        for _ in range(48):
            mid = (lo+hi)*.5
            base = max(h.max(), d.max()+mid)
            gaps = np.maximum.reduceat(np.exp(h-base)-np.exp(d+mid-base), starts)
            gaps[optional] = np.maximum(gaps[optional], 0.)
            if gaps.sum() > 0:
                lo = mid
            else:
                hi = mid
    return float(hi)+1.e-10


def envelope(center, request):
    """Log bounds on A_F/D and A_G/D for one request, plus proposal masses.

    Group sources by their mask. The global maximum ratio can only increase
    if assignments of different mask groups are allowed to vary independently.
    With complementary singleton masks, each group's choices are independent
    and the two component bounds are individually sharp (up to roundoff).
    Without a quick certificate of coverage, include one in the range
    for each ratio to handle possible completions outside the union.
    """
    req = _validate(np.asarray(request)[None, :], center.f.p.shape[1])[0]
    trained = center.requests
    ok = ~((trained >= 0) & (req >= 0) & (trained != req)).any(1)
    if ok.any():
        upper, lower = _component_bounds(center, req, ok)
    else:
        # No training cylinder intersects the query: pure joint mixture.
        upper, lower = np.zeros(2), np.zeros(2)
    log_multiplier = np.array([np.log(center.weight), np.log1p(-center.weight)])
    log_multiplier += [logsumexp(ex.parts(req[None,:])) for ex in (center.f, center.g)]
    log_z = logsumexp(log_multiplier+upper)
    return dict(log_upper=upper, log_lower=lower, log_envelope=log_z,
                proposal=_normalize(log_multiplier+upper),
                acceptance_lower=float(np.exp(logsumexp(log_multiplier+lower)-log_z)))


def _component_bounds(center, req, ok):
    rows, inv = np.unique(center.requests[ok], axis=0, return_inverse=True)
    # Merge repeated fitting requests before testing exhaustive masks.
    coef = np.full((len(rows), 3), -np.inf)
    np.logaddexp.at(coef, inv.reshape(-1), np.column_stack((center.af,center.ag,center.a))[ok])
    masks, groups, sizes = np.unique(rows >= 0, axis=0, return_inverse=True, return_counts=True)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    free = masks[:, req < 0].sum(1)
    # A group has every free assignment iff it has exactly 2**free rows.
    # Saturate the shift once the group size cannot fit in an int64.
    optional = (free >= 63) | (sizes != np.left_shift(np.int64(1), np.minimum(free, 62)))
    coef = coef[groups.reshape(-1).argsort()]
    d = coef[:,2]
    upper = np.array([_bound(h,d,starts,optional) for h in coef[:,:2].T])
    lower = -np.array([_bound(d,h,starts,optional) for h in coef[:,:2].T])
    if optional.all() and not _simple_cover(rows[:, req < 0]):
        # The query might contain uncovered states, where both ratios
        # equal one. Widening these bounds is safe even for a full cover.
        upper = np.maximum(upper, 0.)
        lower = np.minimum(lower, 0.)
    return upper, lower


def sample(center, request, n=100, seed=2, max_proposals=1_000_000):
    """Exact conditional draws from the fitted center by rejection sampling.

    The proposal selects J with mass proportional to prior(J) J(request) U_J,
    draws X from J conditioned on the request, and accepts with probability
    A_J(X)/(D(X) U_J). This leaves the unnormalized target on the request.
    The proposal budget is a hard stop, never an approximate fallback.
    """
    if int(n) != n or n < 1 or max_proposals < n:
        raise ValueError("Require 1 <= n <= max_proposals")
    env = envelope(center, request)
    req = np.asarray(request, dtype=np.int8)
    streams = [_rng(seed, 3, j) for j in range(4)]
    samples = []
    total = accepted = 0
    while accepted < n:
        size = min(max(32, n-accepted), 4096, max_proposals-total)
        if size < 1:
            raise RuntimeError(f"Exhausted {max_proposals} proposals with {accepted}/{n} draws")
        picks = streams[0].random(size) >= env["proposal"][0]
        x = np.empty((size, len(req)), np.int8)
        for j, ex in enumerate((center.f, center.g)):
            mask = picks == j
            if mask.any():
                x[mask] = ex.sample(req[None, :], int(mask.sum()), streams[1+j])[0]
        op, _ = _operator(x, center.requests, False)
        num = np.where(picks, _logsum(op, center.ag, extend=True), _logsum(op, center.af, extend=True))
        log_accept = num-_logsum(op, center.a, extend=True)-env["log_upper"][picks.astype(int)]
        if log_accept.max() > 0 or not np.isfinite(log_accept).all():
            raise ArithmeticError("Invalid envelope")
        keep = streams[3].random(size) < np.exp(log_accept)
        samples.append(x[keep])
        total += size
        accepted += int(keep.sum())
    # Include any surplus in the last block when reporting efficiency.
    return np.vstack(samples)[:n], dict(proposals=total, accepted=accepted,
            rate=accepted/total, acceptance_lower=env["acceptance_lower"])


def wide_draws(root, protocol):
    """Rebuild the first 256-draw center per domain and sample every test request."""
    import wide_center as wide
    names = wide.hd.check_protocol(protocol)
    result = {}
    for domain in ("celeba", "sun", "cub"):
        (f, g), train, test, info = wide.experts(root, domain, names)
        k = info["k"]
        c = fit(f, g, train, n=256, seed=[wide.BASE, k, 103, 256, 0])
        rows = []
        for j, r in enumerate(test):
            x, diag = sample(c, r, n=256, seed=[wide.BASE, k, 716, j])
            mask = r >= 0
            assert (x[:, mask] == r[mask]).all()
            rows.append(diag)
        accepted = sum(r["accepted"] for r in rows)
        total = sum(r["proposals"] for r in rows)
        result[domain] = dict(requests=len(rows), weight=c.weight, returned=256*len(rows),
                              accepted=accepted, proposals=total, rate=accepted/total,
                              min_rate=min(r["rate"] for r in rows),
                              min_lower=min(r["acceptance_lower"] for r in rows), rows=rows)
    return result


def partial_cover_check():
    """Verify fitting and prediction across and beyond training components."""
    from itertools import product
    x = _cube(4)
    f = Mixture([[.4,-.8,.3,-.1]], [0.])
    g = Mixture([[-.8,.5,-.7,.9]], [0.])
    a, b = np.exp(f.logmass(x)), np.exp(g.logmass(x))
    # Two disjoint training cylinders. Within either one, the exact optimum
    # at weight w is the ordinary mixture of its conditional laws.
    pair = np.array([[0,0,-1,-1],[1,1,-1,-1]], np.int8)
    exact = fit(f,g,pair,n=None,rho=[.2,.8])
    fixed = balance(f,g,pair,exact.weight,rho=[.2,.8])
    for row in pair:
        ok = _mask(x,row[None,:])[:,0]
        target = exact.weight*a[ok]/a[ok].sum()+(1-exact.weight)*b[ok]/b[ok].sum()
        for c in (exact, fixed):
            np.testing.assert_allclose(_normalize(c.logmass(x[ok])), target, atol=1.e-12, rtol=0)

    # Overlapping training cylinders and one disjoint component. Test every
    # partial query, including those with no covered completions.
    req = np.array([[0,0,-1,-1],[0,-1,0,-1],[1,0,1,-1]], np.int8)
    c = fit(f,g,req,n=128,seed=196)
    legal = _mask(x,req)
    valid = legal.any(1)
    coeff = legal @ np.exp(np.column_stack((c.af,c.ag,c.a)))
    coeff[~valid] = 1.
    ratios = coeff[:,:2]/coeff[:,2:]
    mass = c.weight*a*ratios[:,0]+(1.-c.weight)*b*ratios[:,1]
    np.testing.assert_allclose(np.exp(c.logmass(x)), mass, atol=1.e-13, rtol=0)
    err = 0.
    for t in product((-1,0,1), repeat=x.shape[1]):
        row = np.array(t)
        ok = _mask(x,row[None,:])[:,0]
        env = envelope(c,row)
        lo, hi = np.exp(env["log_lower"]), np.exp(env["log_upper"])
        assert (lo <= ratios[ok]).all() and (ratios[ok] <= hi).all()
        if not valid[ok].any():
            assert (hi == 1.).all() and (lo == 1.).all()
        proposals = np.stack((a[ok]/a[ok].sum(), b[ok]/b[ok].sum()))
        accepted = env["proposal"] @ (proposals*(ratios[ok]/hi).T)
        assert env["acceptance_lower"]-1.e-12 <= accepted.sum() <= 1.+1.e-12
        delta = accepted/accepted.sum()-mass[ok]/mass[ok].sum()
        err = max(err, .5*abs(delta).sum())
    assert err < 1.e-12
    # Fully observed test rows give exact (unnormalized) log masses, with
    # no Monte Carlo variability even for rows outside the union.
    ev = evaluate(c, x, n=8)
    np.testing.assert_allclose(ev["log_mass"], np.log(mass), atol=1.e-12, rtol=0)
    np.testing.assert_allclose(ev["risks"], 0., atol=1.e-12, rtol=0)
    outside = np.array([1,1,-1,-1])
    draws, info = sample(c, outside, n=64, max_proposals=64)
    assert info["rate"] == 1 and (draws[:,:2] == 1).all()

    # Every singleton fixes zero, so just the all-one plan lies outside.
    # A recursive cover check could descend through all 1025 coordinates.
    k = 1025
    singles = np.full((k,k), -1, np.int8)
    np.fill_diagonal(singles, 0)
    uniform = Mixture(np.zeros((1,k)), [0.])
    wide = fit(uniform, uniform, singles, n=1, seed=4)
    one = np.ones(k, dtype=np.int8)
    np.testing.assert_allclose(wide.logmass(one[None,:]), -k*np.log(2.), atol=1.e-10, rtol=0)
    samples, info = sample(wide, one, n=2, max_proposals=2)
    assert (samples==1).all() and info["rate"] == 1
    return dict(queries=3**x.shape[1], max_rejection_tv=err, wide_bits=k)


def self_test():
    """Small exhaustive checks of compression, diagnostics and exact sampling."""
    import radius
    rng = np.random.default_rng(472)
    k = 6
    x = _cube(k)
    f, g = [Mixture(rng.normal(size=(3,k)), rng.normal(size=3)) for _ in range(2)]
    req = np.full((7,k), -1, dtype=np.int8)
    req[:6][np.arange(6), np.arange(6)//2] = np.arange(6)%2
    req[6, 2:4] = (0, 1)
    workload = [tuple((int(j),int(r[j])) for j in np.flatnonzero(r >= 0)) for r in req]
    a, b = np.exp(f.logmass(x)), np.exp(g.logmass(x))
    q, ref = radius.Workload(k, workload).solve(a, b)
    c = fit(f, g, req, n=None)
    fixed = balance(f, g, req, c.weight)
    tv = .5*abs(q-_normalize(c.logmass(x))).sum()
    tv_active = .5*abs(_normalize(fixed.logmass(x))-_normalize(c.logmass(x))).sum()
    assert tv < 1.e-8 and abs(ref["weight"]-c.weight) < 1.e-8 and tv_active < 1.e-8
    assert c.stats["classes"] < len(x) and fixed.stats["active"] == 4
    # The approximate center is still a single positive law.
    fitted = fit(f, g, req, n=1024, seed=17)
    finite = _normalize(fitted.logmass(x))
    sample_tv = .5*abs(q-finite).sum()
    test = np.array([-1,0,-1,-1,1,-1], dtype=np.int8)
    ok = _mask(x, test[None,:])[:, 0]
    states = x[ok]
    h = _mask(states, req).astype(float)
    coeffs = np.column_stack((fitted.af, fitted.ag, fitted.a))
    cf, cg, den = (h @ np.exp(coeffs)).T
    env = envelope(fitted, test)
    u = np.exp(env["log_upper"])
    accept = np.stack((cf, cg))/(den*u[:,None])
    assert accept.max() <= 1.
    proposals = np.stack([law[ok]/law[ok].sum() for law in (a,b)])
    accepted = env["proposal"] @ (proposals*accept)
    rate = accepted.sum()
    assert env["acceptance_lower"] <= rate <= 1.
    exact = finite[ok]/finite[ok].sum()
    acceptance_tv = .5*abs(accepted/rate-exact).sum()
    assert acceptance_tv < 1.e-12
    samples, info = sample(fitted, test, n=20000)
    codes = samples @ (1 << np.arange(k))
    empirical = np.bincount(codes, minlength=len(x))/len(samples)
    assert empirical[~ok].sum() == 0.
    draw_tv = .5*abs(empirical[ok]-exact).sum()
    assert draw_tv < .04 and abs(info["rate"]-rate)<.03
    ev = evaluate(fitted, test[None,:], n=16384, seed=17)
    risk = np.sum(proposals*np.log(proposals/exact), axis=1)
    assert np.all(abs(ev["risks"][0,2]-risk) <= 6.*ev["se"][0,2]+1.e-10)
    # An extremely rare conditioned bit does not require unconditional hits.
    rare = [Mixture([[v,0.,-.3]], [0.]) for v in (-34.,-32.)]
    c2 = fit(*rare, req[:6,:3], n=32, seed=387)
    t = np.array([1,0,-1])
    draws, _ = sample(c2,t,n=256)
    assert (draws[:,:2]==t[:2]).all()
    support = np.array([[1,0,0],[1,0,1]])
    legal = _mask(support, c2.requests)
    maximum = np.max(np.log(legal@np.exp(np.column_stack([c2.af,c2.ag]))) -
                     np.log(legal@np.exp(c2.a))[:,None], axis=0)
    np.testing.assert_allclose(envelope(c2,t)["log_upper"], maximum, rtol=0, atol=1.e-8)
    # Even an optimal center has no distribution-free acceptance floor.
    hard = fit(Mixture([[-20.]], [0.]), Mixture([[0.]], [0.]), [[-1],[0],[1]], n=None)
    worst = np.exp(logsumexp(hard.logmass(_cube(1)))-envelope(hard, [-1])["log_envelope"])
    assert worst < 1.e-6
    partial_cover_check()
    return dict(exact_tv=tv, active_tv=tv_active, empirical_fit_tv=sample_tv,
                analytic_rejection_tv=acceptance_tv, draw_tv=draw_tv,
                acceptance=float(rate), measured=info["rate"], hard_case_acceptance=float(worst))


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from channel import save

    cli = argparse.ArgumentParser(description="Run exact small checks or the wide sampling benchmark")
    cli.add_argument("--protocol", type=Path, default=Path(__file__).resolve().parents[1]/"code/protocol")
    cli.add_argument("--wide", type=Path, metavar="ROOT", help="prepared high-dimensional data root")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = wide_draws(args.wide, args.protocol) if args.wide else self_test()
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        save(args.output, (text+"\n").encode())
    else:
        print(text)
