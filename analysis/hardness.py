"""Small high-precision simulation of the center-marginal counting reduction.

python analysis/hardness.py --output hardness.json

Each edge (i,j) is the clause x_i OR x_j. The oracle explicitly sums the
smoothed laws of the two experts, maximizing their weighted JS by safeguarded
Newton iteration. Only a rounded sensor probability is exposed to the
reduction. The oracle simulator and the reference check enumerate assignments.
Neither is intended to solve the counting problem efficiently.
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import mpmath as mp
from channel import save


EXAMPLES = (
    ("edge", 2, [(0,1)]),
    ("path", 4, [(0,1),(1,2),(2,3)]),
    ("chorded cycle", 5, [(0,1),(1,2),(2,3),(3,4),(4,0),(0,2)]),
)


def _tag_laws(delta):
    """Rows index the two observed tag bits, sensor and auxiliary coin."""
    bits = list(product((0,1), repeat=4))
    def probabilities(row):
        def column(observed):
            # Each original bit passes independently through the same BSC.
            p = [delta+(1-2*delta)*v for v in row]
            return mp.fprod(a if bit else 1-a for a, bit in zip(p, observed))
        return [column(b) for b in bits]
    half = mp.mpf(".5")
    payload = []
    for j in range(2):
        payload.append([probabilities(bits) for bits in
            ((0,0,0,0), (0,1,1-j,0), (1,0,0,half if j else 1), (1,1,0,1 if j else half))])
    return list(zip(*payload[0])), list(zip(*payload[1])), [b[2] for b in bits]


class SensorOracle:
    def __init__(self, n, clauses, delta, eps):
        self.delta, self.eps = delta, eps
        # Under G the n assignment bits are uniform in every tag. Under
        # F's main tag, a violated clause pins both of its bits to zero.
        # The smoothed density ratio to uniform aggregates by edge types.
        groups = Counter()
        for x in product((0,1), repeat=n):
            kinds = Counter(x[i]+x[j] for i,j in clauses)
            groups[tuple(kinds[t] for t in range(3))] += 1
        self.rows = []
        for (a,b,c), count in groups.items():
            ratio = (a*(1-delta)**2+b*delta*(1-delta)+c*delta**2)*4/len(clauses)
            self.rows.append((mp.mpf(count)/(1 << n), ratio))
        self.first, self.second, self.sensor = _tag_laws(delta)
        self.calls = 0
        self.max_error = self.max_residual = mp.mpf(0)

    def __call__(self, s, v):
        self.calls += 1
        weights = (mp.mpf(1)/16, mp.mpf(3)/16, 3*v/4, 3*(1-v)/4)
        first = [mp.fdot(weights, a) for a in self.first]
        second = [mp.fdot(weights, b) for b in self.second]
        f, g, sensor = [], [], []
        for mass, r in self.rows:
            for j, (a,b) in enumerate(zip(first, second)):
                # All auxiliary states are retained, including tag collisions.
                f.append(mass*(a+weights[0]*self.first[j][0]*(1-s)*(r-1)))
                g.append(mass*b)
            sensor.extend(self.sensor)
        tol = self.eps**2
        assert min(f+g)>0 and max(abs(mp.fsum(p)-1) for p in (f,g)) < tol
        diff = [a-b for a,b in zip(f,g)]
        const = mp.fsum(a*mp.log(a)-b*mp.log(b) for a,b in zip(f,g))
        lo, hi, w = 0, 1, mp.mpf(".5")
        for _ in range(32):
            center = [b+w*d for b,d in zip(g,diff)]
            slope = const-mp.fsum(d*mp.log(q) for d,q in zip(diff,center))
            if abs(slope) < tol:
                break
            if slope > 0:
                lo = w
            else:
                hi = w
            curvature = mp.fsum(d*d/q for d,q in zip(diff,center))
            step = w+slope/curvature
            w = step if lo < step < hi else (lo+hi)/2
        else:
            raise ArithmeticError("Center solve failed")
        signal = mp.fdot(center, sensor)
        gain = (1-2*self.delta)*3/16
        assert abs(signal-(self.delta+gain*w)) < tol
        # -JS'' >= ||F-G||_1^2 >= 4*gain^2 by the sensor event.
        error_bound = abs(slope)/(4*gain**2)
        self.max_residual = max(self.max_residual, abs(slope))
        rounded = mp.nint(signal/self.eps)*self.eps
        self.max_error = max(self.max_error, (abs(rounded-signal)+gain*error_bound)/self.eps)
        assert self.max_error < 1
        return rounded


def recover_derivative(oracle, s, bits, delta, eps):
    """Use only the rounded marginal to locate the derivative's zero in v."""
    left, right = mp.mpf(0), mp.mpf(1)
    for _ in range(2*bits+2):
        v = (left+right)/2
        estimate = (oracle(s,v)-delta)/((1-2*delta)*3/16)
        if abs(estimate-.5) <= 8*eps:
            break
        if estimate > .5:
            right = v
        else:
            left = v
    else:
        v = (left+right)/2
    return -6*(2*v-1)*mp.log(mp.mpf(4)/3)


def kernel(r):
    return r*mp.log(r)-(r-1)*mp.log((1+r)/2)


def difference(values):
    return values[2]-2*values[1]+values[0]


def experiment(name, n, clauses):
    m = len(clauses)
    assert m and all(0<=i<n and 0<=j<n and i!=j for i,j in clauses)
    bits = n+m.bit_length()+12
    with mp.workprec(14*bits+80):
        t = mp.mpf(2)**(-bits)
        eps, delta = t**3, t**10
        oracle = SensorOracle(n, clauses, delta, eps)
        points = [t, 2*t, 3*t]
        estimates = [recover_derivative(oracle, s, bits, delta, eps) for s in points]
        zero = difference([kernel(s) for s in points])
        raw = (1 << n)*difference(estimates)/zero
        recovered = int(mp.nint(raw))

        # Independent verification starts after recovery has finished.
        violated = [sum(not (x[i] or x[j]) for i,j in clauses)
                    for x in product((0,1), repeat=n)]
        expected = violated.count(0)
        direct = [mp.fsum(kernel(s+(1-s)*4*k/m) for k in violated)/(1 << n)
                  for s in points]
        errors = [abs(a-b) for a,b in zip(direct,estimates)]
        assert zero >= t/6 and max(errors) <= t*t
        assert abs(raw-expected) < .5 and recovered == expected
        return dict(name=name, variables=n, clauses=clauses, bits=bits, precision=mp.mp.prec,
                    noise_exponent=10*bits, sensor_precision_bits=3*bits,
                    calls=oracle.calls, reference=expected, recovered=recovered,
                    before_rounding=mp.nstr(raw,20), count_error=float(abs(raw-expected)),
                    max_derivative_error=float(max(errors)),
                    derivative_error_over_t_squared=float(max(errors)/(t*t)),
                    max_sensor_error_over_epsilon=float(oracle.max_error),
                    max_smoothed_derivative_residual=float(oracle.max_residual))


def run():
    rows = [experiment(*example) for example in EXAMPLES]
    return dict(examples=rows, calls=sum(r["calls"] for r in rows),
                max_count_error=max(r["count_error"] for r in rows),
                max_derivative_error=max(r["max_derivative_error"] for r in rows),
                max_relative_to_t_squared=max(r["derivative_error_over_t_squared"] for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = json.dumps(run(), indent=2, allow_nan=False)
    if args.output:
        save(args.output,(result+"\n").encode())
    else:
        print(result)
