"""Unrestricted minimax imitation on the paired fitting requests.

python analysis/free_radius.py --protocol code/protocol --output out.json
python analysis/free_radius.py --fits "$RUN/matched" --output out.json

Each request may use its own answer law. Only the adversarial weight w on
the conditional expert A is common across requests. Maximize the mean
weighted JS over w, not separately for each request. Replay solves the same
scalar equation using compressed moments and checks the two direct risks.
No test requests, teacher samples or labels are required.
"""
import argparse
import gzip
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import compromise as line
import paired
import trees

FILE = Path(__file__).with_name("free_radius_scores.json.gz")
REFERENCE = FILE.with_name("radius_scores.json.gz")
ORDER = 44
# For |2w-1| <= 1/2, |z| <= 1 the absolute tail of log(1+(2w-1)z)
# is at most this large. The direct risk imbalance certifies the root.
TAIL = 2.**(-ORDER)/(ORDER+1)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def risks(row, w):
    # Under h=(p+r)/2 let z=(p-r)/(p+r). Expert moment j is
    # E_h[z^j] +/- E_h[z^(j+1)]. The center has density 1+(2w-1)z vs h.
    assert .25 <= w <= .75
    m = np.asarray(row["moments"])
    assert m.shape == (ORDER+1,) and abs(m[0]) < 1e-12 and abs(m).max() <= 1.+1e-12
    j = np.arange(1, ORDER+1)
    coef = (1.-2.*w)**j / j
    return np.asarray(row["half"]) + np.stack((m[:-1]+m[1:], m[:-1]-m[1:])) @ coef


def solve(row):
    # Derivative of mean JS_w is R_A(w)-R_B(w), nonincreasing.
    def slope(w):
        ra, rb = risks(row, w)
        return ra-rb
    if abs(slope(.5)) < 1.e-15:
        return .5
    assert slope(.25) > 0 > slope(.75)
    lo, hi = .25, .75
    for _ in range(48):
        mid = (lo+hi)*.5
        if slope(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)*.5


def fit(a, b, idx):
    # Flatten the joint laws on (fitting request, reply) with equal row mass.
    def flatten(law):
        return np.concatenate([law[i]/law[i].sum() for i in idx])/len(idx)
    p, r = flatten(a), flatten(b)
    h = (p+r)*.5
    z = (p-r)/(p+r)
    row = dict(half=[line.kl(p, h), line.kl(r, h)], moments=[])
    power = h.copy()
    for _ in range(ORDER+1):
        power *= z
        row["moments"].append(float(power.sum()))
    w = solve(row)
    # Recondition from the two original tables and sum directly, with
    # neither moment approximation nor a flattened joint in this check.
    totals = np.zeros(2)
    for i in idx:
        x, y = a[i], b[i]
        x, y = x/x.sum(), y/y.sum()
        q = w*x+(1.-w)*y
        totals += [x @ np.log(x/q), y @ np.log(y/q)]
    row.update(weight=w, from_a=totals[0]/len(idx), from_b=totals[1]/len(idx))
    return row


def requests(folder):
    edges = paired.read(folder/"edges_validation.json")
    return sorted(set().union(*(paired.requests(e) for e in edges)))


def extract(fits, protocol):
    data = {}
    for d in paired.DOMAINS:
        folder = protocol/d
        req = requests(folder)
        k = len(paired.read(folder/"attrs_selected.json"))
        cap = paired.read(folder/"capacity.json")["selected_C"]
        codes = np.arange(1 << k)
        idx = [line.indices(codes, s) for s in req]
        data[d] = dict(requests=len(req), models={})
        for model in paired.LLMS:
            n = (50 if model == "qwen3-8b" else 150) if d == "celeba" else 25
            a, b = line.fitted_laws(fits, d, model, trees.states(k), len(req)*n, cap)
            rows = [fit(x, y, idx) for x, y in zip(a.T, b.T)]
            data[d]["models"][model] = rows
            print(d, model, np.mean([t["from_a"] for t in rows]), flush=True)
    return dict(order=ORDER, seeds=line.SEEDS, domains=data)


def summarize(data, protocol):
    assert data["order"] == ORDER and tuple(data["seeds"]) == line.SEEDS
    ref, half = read(REFERENCE), read(line.FILE)["domains"]
    stats, settings = [], {}
    for d in paired.DOMAINS:
        block = data["domains"][d]
        assert block["requests"] == len(requests(protocol/d))
        settings[d] = {}
        for model in paired.LLMS:
            rows = block["models"][model]
            fitted = ref[d]["models"][model]["fits"]
            js = half[d]["models"][model]["fit_js"]
            assert len(rows) == len(fitted) == len(js) == len(line.SEEDS)
            per_seed = []
            for i, (row, cert, j) in enumerate(zip(rows, fitted, js)):
                w = solve(row)
                assert abs(w-row["weight"]) < 1.e-12
                ra, rb = row["from_a"], row["from_b"]
                err = max(abs(risks(row, w)-[ra, rb]))
                assert err < 1.e-12 and abs(ra-rb) < 1.e-12
                assert abs(np.mean(row["half"])-j) < 1.e-12
                u = cert["weight"]
                fixed = np.array([u, 1.-u]) @ risks(row, u)
                assert abs(fixed-cert["js"]) < 1.e-12
                # Any answer has max risk >= JS_w. The mixture at w
                # attains max(R_A,R_B), giving both sides of the optimum.
                lower, free = w*ra+(1.-w)*rb, max(ra, rb)
                ca, cb = cert["from_a"], cert["from_b"]
                compatible = max(ca, cb)
                dual = u*ca+(1.-u)*cb
                assert abs(dual-fixed-cert["cost"]) < 1.e-10
                assert cert["row"] < 1.e-12 and cert["column_l1"] < 1.e-11
                assert -1.e-12 < cert["kl"] < 1.e-8
                gap = compatible-dual+max(0., cert["kl"])
                assert gap < 1.e-8 and max(j, fixed) <= free+1.e-12
                assert free <= compatible+1.e-10
                item = dict(seed=i, weight=w, from_a=ra, from_b=rb, free=free,
                            compatible=compatible, premium=compatible-free,
                            gain_over_half=free-j, gain_over_compatible_js=free-fixed,
                            imbalance=abs(ra-rb), direct_error=err,
                            free_gap=free-lower, compatible_gap=gap)
                per_seed.append(item)
                stats.append(item)
            settings[d][model] = per_seed
    def describe(key):
        a = np.array([x[key] for x in stats])
        return dict(mean=a.mean(), minimum=a.min(), maximum=a.max())
    assert len(stats) == 60
    summary = {key: describe(key) for key in stats[0] if key != "seed"}
    return dict(fits=len(stats), units="nats per reply", weight_on="conditional",
                series_tail_bound=TAIL, summary=summary, settings=settings)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, default=line.PROTOCOL)
    cli.add_argument("--fits", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    raw = extract(args.fits, args.protocol) if args.fits else read(FILE)
    answer = summarize(raw, args.protocol)
    if args.fits:
        payload = json.dumps(raw, separators=(",", ":"), allow_nan=False).encode()
        line.write(FILE, gzip.compress(payload, mtime=0))
    line.write(args.output, (json.dumps(answer, indent=2, allow_nan=False)+"\n").encode())
    print(json.dumps(answer["summary"], indent=2))
