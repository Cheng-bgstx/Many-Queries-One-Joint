"""Fit a compatible center from aggregate reply counts on CPU.

python analysis/center_demo.py
python analysis/center_demo.py --domain sun --list-attributes
python analysis/center_demo.py --domain celeba --given Smiling=1 Eyeglasses=0 --refine Wearing_Hat
python analysis/center_demo.py --protocol code/protocol --all --output center_demo.json

Requires NumPy, SciPy, planner_counts.json.gz and the request manifests.
Each expert is a smoothed table with one uniform pseudo-record. These are
separate fits from the mixture models. The default query fixes open_area=1
on SUN. Pass --given with no assignments to query the unconditional law.
"""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys

import grid  # Set single-threaded BLAS before importing NumPy.
import numpy as np
from scipy.optimize import brentq
import compromise as line
import counts
import paired
import radius
import trees

ARMS = ("conditional", "pooled", "half", "prior", "center")
METRICS = ("kl_from_conditional", "kl_from_pooled", "worst_kl", "teacher_nll", "teacher_tv")


def fit(histogram, budget, incidence, workload):
    """Fit all five laws using only the uniform fitting workload."""
    sizes = np.full(len(workload.r), budget, dtype=float)
    tables, diag = grid.fit(histogram, incidence, sizes)
    a, b = tables["conditional"], tables["pooled"]
    # In R_A - R_B the new joint's request normalizers cancel.
    za, zb = incidence @ a, incidence @ b
    u = a * (incidence.T @ (1./za)) / len(za)
    v = b * (incidence.T @ (1./zb)) / len(zb)
    constant = u @ np.log(a) - v @ np.log(b) - np.log(za/zb).mean()

    def mix(t):
        return (1.-t)*a+t*b

    def gap(t):
        return constant - (u-v) @ np.log(mix(t))

    t = brentq(gap, 0., 1., xtol=1.e-13) if abs(gap(.5)) > 1.e-13 else .5
    center, cert = workload.solve(a, b)
    laws = np.column_stack((a, b, mix(.5), mix(t), center))
    if not (laws > 0.).all():
        raise ValueError("Expected strictly positive laws")
    np.testing.assert_allclose(laws.sum(0), 1., atol=1.e-11, rtol=0)
    # Recompute average forward KL from each expert to each joint.
    z = incidence @ laws
    risks = np.array([mu @ np.log(p[:, None]/laws) - np.log(mass[:, None]/z).mean(0)
                      for p, mu, mass in ((a, u, za), (b, v, zb))])
    np.testing.assert_allclose(risks[:, -1], [cert["from_a"], cert["from_b"]], atol=1.e-10, rtol=0)
    bound = abs(cert["from_a"]-cert["from_b"])+max(0., cert["kl"])
    worst = risks.max(0)
    if (abs(np.diff(risks[:, -2])[0]) > 1.e-9 or bound > 1.e-8 or
            worst[4] > worst[3]+1.e-8 or worst[3] > worst[2]+1.e-8):
        raise ArithmeticError("Check the training optimum")
    info = dict(fit_requests=len(sizes), fit_records=int(sizes.sum()),
                grid_relative_residual=diag["relative_residual"],
                prior_pooled_share=t, center_dual_weight_on_conditional=cert["weight"],
                center_gap_bound=bound, fit_worst_kl=dict(zip(ARMS, worst.tolist())))
    return laws, info


def condition(joint, states, given):
    mask = np.ones(len(states), bool)
    for j, value in given.items():
        mask &= states[:, j] == value
    mass = joint * mask
    return mass/mass.sum()


def query(law, attrs, given, refine, seed, samples):
    """Sum over the full cube. Only the example plans involve randomness."""
    states = trees.states(len(attrs))
    parent = condition(law, states, given)

    def probabilities(p, locks):
        values = (states.T @ p).clip(0., 1.)
        for j, bit in locks.items():
            values[j] = float(bit)
        return dict(zip(attrs, values.tolist()))

    ids = np.random.default_rng(seed).choice(len(parent), samples, p=parent)
    plans = [dict(zip(attrs, states[i].tolist())) for i in ids]
    if any(plan[attrs[j]] != value for plan in plans for j, value in given.items()):
        raise ArithmeticError("A sample violated the request")
    result = dict(given={attrs[j]: v for j, v in given.items()}, probability_one=probabilities(parent, given),
                  seed=seed, plans=plans)
    if refine is not None:
        weights = np.array([parent[states[:, refine] == i].sum() for i in (0, 1)])
        children = [condition(law, states, {**given, refine: bit}) for bit in (0, 1)]
        residual = .5*np.abs(parent-weights @ np.stack(children)).sum()
        if residual > 1.e-11:
            raise ArithmeticError("The full-plan refinement identity failed")
        result["refinement"] = dict(attribute=attrs[refine], full_plan_tv=residual,
            branches=[dict(value=i, weight=weights[i],
                           probability_one=probabilities(p, {**given, refine: i}))
                      for i, p in enumerate(children)])
    return result


def evaluate(laws, test, edges, k, n):
    """Condition every frozen law on each disjoint parent, with no sampling."""
    if set(test) != {str(e["id"]) for e in edges}:
        raise ValueError("Unexpected test requests")
    codes = np.arange(len(laws))
    rows = []
    for edge in edges:
        key = trees.key(edge["coarse"])
        idx = line.indices(codes, key)
        p = laws[idx]
        p /= p.sum(0)
        h = counts.unpack(test[str(edge["id"])], k)
        if h.sum() != n or h[idx].sum() != n:
            raise ValueError("Unexpected test counts or support")
        teacher = h[idx]/n
        kl = [line.kl(p[:, j:j+1], p) for j in (0, 1)]
        triples = np.array(list(combinations(range(k-len(key)), 3)))
        proj = trees.projection(np.column_stack((p, teacher)), triples)
        tv = trees.distance(proj[:-1], proj[-1])
        rows.append([*kl, -teacher @ np.log(p), tv])
    a, b, nll, tv = np.mean(rows, axis=0)
    # Maximize after averaging over the requests, within a single fit.
    return np.column_stack((a, b, np.maximum(a, b), nll, tv))


def report(matrix):
    return {name: dict(zip(METRICS, row.tolist())) for name, row in zip(ARMS, matrix)}


def benchmark(data, protocol):
    fits = {}
    for d in paired.DOMAINS:
        for m, (laws, info, requests) in train(d, paired.LLMS, data, protocol).items():
            fits[d, m] = laws, info, requests
        print("Fitted", d, file=sys.stderr, flush=True)
    # No test manifests or test histograms enter the fits above.
    settings, scores = {}, []
    for d in paired.DOMAINS:
        folder = protocol/d
        k = len(paired.read(folder/"attrs_selected.json"))
        edges = paired.read(folder/"edges_test.json")
        settings[d] = {}
        for m in paired.LLMS:
            laws, info, requests = fits[d, m]
            held = [e for e in edges if requests.isdisjoint(paired.requests(e))]
            matrix = evaluate(laws, data[d][m]["test"], held, k, 1000 if d == "celeba" else 500)
            scores.append(matrix)
            settings[d][m] = dict(**info, unseen_requests=len(held), unseen=report(matrix))
    x = np.stack(scores)
    return dict(fits=len(x), units="KL and NLL in nats, TV averaged over open triples",
        averaging="Equal weight per setting. Worst KL is the larger of two request means within a fit.",
        mean=report(x.mean(0)), center_lower_worst_kl_than={
            name: int((x[:, -1, 2] < x[:, j, 2]).sum()) for j, name in enumerate(ARMS[:-1])},
        settings=settings)


def train(domain, models, data, protocol):
    folder = protocol/domain
    k = len(paired.read(folder/"attrs_selected.json"))
    req = set().union(*(paired.requests(e) for e in paired.read(folder/"edges_validation.json")))
    workload = radius.Workload(k, sorted(req))
    incidence = grid.incidence(trees.states(k), workload.r)
    out = {}
    for m in models:
        histogram = counts.unpack(data[domain][m]["fit"], k)
        laws, info = fit(histogram, grid.budget(domain, m), incidence, workload)
        out[m] = laws, info, req
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--protocol", type=Path, default=grid.PROTOCOL)
    cli.add_argument("--domain", choices=paired.DOMAINS)
    cli.add_argument("--model", choices=paired.LLMS)
    cli.add_argument("--given", action="extend", nargs="*", metavar="NAME=BIT")
    cli.add_argument("--refine", metavar="NAME", help="a free attribute to split on")
    cli.add_argument("--samples", type=int, default=2, help="number of plans to draw, zero for none")
    cli.add_argument("--seed", type=int, default=7, help="only affects the example plans")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="fit and score all 12 settings")
    mode.add_argument("--list-attributes", action="store_true")
    cli.add_argument("--output", type=Path, help="write JSON to this file instead of stdout")
    args = cli.parse_args()
    domain = args.domain or "sun"
    model = args.model or paired.LLMS[0]
    attrs = paired.read(args.protocol/domain/"attrs_selected.json")

    def field(name):
        names = [x.casefold() for x in attrs]
        if name.casefold() not in names:
            cli.error(f"Unknown attribute {name!r} for {domain}. Choose from {', '.join(attrs)}")
        return names.index(name.casefold())

    def records():
        return json.loads(gzip.decompress(counts.FILE.read_bytes()))

    if args.all:
        if args.domain or args.model or args.given is not None or args.refine:
            cli.error("--all scores all settings and cannot take a single query")
        output = benchmark(records(), args.protocol)
    elif args.list_attributes:
        output = dict(domain=domain, attributes=attrs)
    else:
        if args.samples < 0 or args.seed < 0:
            cli.error("--samples and --seed must be nonnegative")
        given = {}
        if args.given is None and domain == "sun":
            given[field("open_area")] = 1
        for arg in args.given or []:
            name, _, value = arg.partition("=")
            if value not in ("0", "1"):
                cli.error(f"Expected NAME=0 or NAME=1, received {arg!r}")
            j = field(name)
            if j in given:
                cli.error(f"Duplicate attribute {name!r}")
            given[j] = int(value)
        if args.refine is not None:
            refine = field(args.refine)
        elif args.given is None and domain == "sun":
            refine = field("vegetation")
        else:
            refine = next((j for j in range(len(attrs)) if j not in given), None)
        if refine in given:
            cli.error("Choose a refinement that is not already fixed")
        laws, info, _ = train(domain, [model], records(), args.protocol)[model]
        result = query(laws[:, -1], attrs, given, refine, args.seed, args.samples)
        output = dict(domain=domain, model=model, center=result, training=info)
    text = json.dumps(output, indent=2, allow_nan=False)
    if args.output:
        line.write(args.output, (text+"\n").encode())
    else:
        print(text)


if __name__ == "__main__":
    main()
