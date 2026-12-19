"""Retrospective forecasts of the gain from expansion to conditional fitting.

python analysis/forecast.py --protocol code/protocol --output out.json
python analysis/forecast.py --protocol code/protocol --output out.json --extract ROOT

Offline replay needs NumPy, paired.py, channel.py and forecast_scores.json.gz.
Extraction additionally needs the archived test pools, plans, SDXL-Turbo
decodings and the plan_scores and edge_scores files. No new fits or renders.

Use the last 150 accepted responses to each of three requests for the pilot.
The first 100 positions of each of the three evaluation streams determine
the outcome. The streams contain different requests and have different
offsets, so replay the original sampling order and check every source row.
Disjoint row indices need not be statistically independent: e.g., collection
could reuse random seeds. The forecast uses the benchmark target prevalence.
"""

import argparse
from collections import Counter
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path
import time

import paired
from channel import save
import numpy as np

FILE = Path(__file__).with_name("forecast_scores.json.gz")
PILOT, EVAL = 150, 100
B, SEED = 100_000, 20261212
D, M = paired.DOMAINS, paired.LLMS
STREAMS = ("coarse", "mix1", "mix2")
ARMS = ("_expand", "_dist")
HEADER = ("p", "D", "L_target", "L_internal", "plan_ex", "plan_cond",
          "image_ex", "image_cond")
FOLDS = ("domain", "teacher", "both")
METHODS = ("mean", "target", "internal", "G", "target_internal")
PAIRS = tuple(combinations(range(len(METHODS)), 2))
FAMILY = 2*2*len(FOLDS)*len(PAIRS)  # two outcomes and two losses


def write(path, payload):
    for retry in range(31):
        try:
            save(path, payload)
            return
        except OSError as exc:
            if exc.errno not in (28, 122) or retry == 30:
                raise
            print("Storage unavailable, retrying", path.name, flush=True)
            time.sleep(10)


def key(s):
    return tuple(sorted((int(i), int(v)) for i, v in s.items()))


def prompts(e):
    a, r = key(e["coarse"]), int(e["refinement_factor"])
    return [a] + [tuple(sorted((*a, (r, v)))) for v in (0, 1)]


def expansion_pools(folder, domain, model, edges, keep, k):
    """Replay code/v2/plans.py for all edges, including excluded ones."""
    n = 500 if domain == "celeba" else 250
    with np.load(folder/f"llm_plans_{model}_test.npz") as f:
        pool = {key(json.loads(s)): f[s] for s in f.files}
        assert len(pool) == len(f.files)
    offsets = Counter()
    used = {q: np.zeros(len(x), bool) for q, x in pool.items()}
    with np.load(folder/f"plans_{model}_expand.npz") as z:
        for i, edge in enumerate(edges):
            if domain != "celeba":  # the historical V2_N mode
                offsets.clear()
            rng = np.random.default_rng([i, 99])
            for j, s in enumerate(STREAMS):
                st = z[f"e{i}_{s}"]
                assert st.shape == (n, k)
                idx = np.zeros(n, int)
                if j:
                    rv = rng.random(n) < edge["q_r1"]
                    np.testing.assert_array_equal(rv, z[f"e{i}_rv{j}"])
                    idx = rv.astype(int) + 1
                for v, q in enumerate(prompts(edge)):
                    places = np.flatnonzero(idx == v)
                    if not len(places):
                        continue
                    a = offsets[q]
                    offsets[q] += len(places)
                    rows = a + np.arange(len(places))
                    np.testing.assert_array_equal(st[places], pool[q][rows])
                    if keep[i]:
                        used[q][rows[places < EVAL]] = True
    active = set().union(*(paired.requests(edges[i]) for i in np.flatnonzero(keep)))
    for q in active:
        assert pool[q].shape == (2*n, k)
        assert np.isin(pool[q], (0, 1)).all()
        assert all(np.all(pool[q][:, j] == v) for j, v in q)
        assert not used[q][-PILOT:].any(), "An outcome row also enters a predictor"
    check = dict(checked_plans=int(len(edges)*3*n), prompts=len(active),
                 used_slots=int(keep.sum())*3*EVAL,
                 distinct_used_rows=sum(int(used[q].sum()) for q in active),
                 pilot_rows=PILOT*len(active),
                 overlap=sum(int(used[q][-PILOT:].sum()) for q in active))
    return {q: pool[q][-PILOT:] for q in active}, check


def tv(a, b):
    return float(np.abs(a-b).sum(axis=-1).mean()*.5)


def pilot(edge, pool, cols):
    parent, child0, child1 = [pool[q] for q in prompts(edge)]
    c, a, b = [paired.hist(x, cols) for x in (parent, child0, child1)]
    p = float(parent[:, edge["refinement_factor"]].mean())
    t = edge["q_r1"]
    return [p, tv(a, b), tv(c, (1-t)*a+t*b), tv(c, (1-p)*a+p*b)]


def excess(streams, cols, n):
    c, u, v = [paired.hist(x[:n], cols) for x in streams]
    return tv(c, u)-tv(u, v)


def published():
    scores = {}
    for tag, filename, metric in [("plan", "plan_scores.csv.gz", "target"),
                                  ("image", "edge_scores.csv.gz", "ex")]:
        with gzip.open(FILE.with_name(filename), "rt") as f:
            for row in csv.DictReader(f):
                if row.get("mode", paired.SD) == paired.SD and int(row["disjoint"]):
                    addr = (tag, row["domain"], row["arm"], int(row["edge"]), int(row["n"]))
                    scores[addr] = float(row[metric])
    return scores


def extract(root, protocol):
    old = published()
    records = dict(columns=HEADER, pilot=PILOT, prefix=EVAL, domains={})
    for domain in D:
        n = 500 if domain == "celeba" else 250
        folder = root/"repro"/("results_v2" + ("" if domain == "celeba" else "_"+domain))
        for f in ("edges_test.json", "edges_validation.json"):
            assert paired.read(folder/f) == paired.read(protocol/domain/f)
        edges, _, keep, groups = paired.protocol(protocol/domain)
        ids = np.flatnonzero(keep).tolist()
        k = len(paired.read(protocol/domain/"attrs_selected.json"))
        tab = dict(ids=ids, groups=groups[keep].tolist(), models={})
        for model in M:
            pool, check = expansion_pools(folder, domain, model, edges, keep, k)
            rows, max_difference = [], 0.
            for i in ids:
                edge = edges[i]
                attrs = sorted(set(range(k))-set(map(int, edge["coarse"])))
                cols = np.array(list(combinations(attrs, 3)))
                rows.append(pilot(edge, pool, cols))
            for tag in ("plan", "image"):
                for arm in ARMS:
                    name = model+arm
                    with np.load(folder/f"plans_{name}.npz") as z:
                        for row, i in zip(rows, ids):
                            edge = edges[i]
                            attrs = sorted(set(range(k))-set(map(int, edge["coarse"])))
                            cols = np.array(list(combinations(attrs, 3)))
                            if tag == "plan":
                                x = [z[f"e{i}_{s}"] for s in STREAMS]
                                rng = np.random.default_rng([i, 99])
                                for branch in (1, 2):
                                    np.testing.assert_array_equal(
                                        x[branch][:, edge["refinement_factor"]],
                                        rng.random(n) < edge["q_r1"])
                            else:
                                file = folder/f"img_{paired.SD}_{name}"/f"edge{i:03d}.npz"
                                with np.load(file) as f:
                                    x = [f["dec_"+s] for s in STREAMS]
                            assert all(a.shape == (n, k) and np.isin(a, (0, 1)).all() for a in x)
                            ref = old[tag, domain, name, i, n]
                            err = abs(excess(x, cols, n)-ref)
                            assert err < 1.e-12
                            max_difference = max(max_difference, err)
                            row.append(excess(x, cols, EVAL))
            check["max_full_stream_error"] = max_difference
            tab["models"][model] = dict(rows=rows, check=check)
            print(domain, model, check, flush=True)
        records["domains"][domain] = tab
    payload = json.dumps(records, allow_nan=False, separators=(",", ":")).encode()
    write(FILE, gzip.compress(payload, mtime=0))


def load(protocol):
    data = json.loads(gzip.decompress(FILE.read_bytes()))
    assert tuple(data["columns"]) == HEADER and data["pilot"] == PILOT and data["prefix"] == EVAL
    blocks, groups, checks = [], [], {}
    for di, d in enumerate(D):
        edges, _, keep, components = paired.protocol(protocol/d)
        ids = np.flatnonzero(keep).tolist()
        tab = data["domains"][d]
        assert tab["ids"] == ids and tab["groups"] == components[keep].tolist()
        groups.append(components[keep])
        checks[d] = {}
        t = np.array([edges[i]["q_r1"] for i in ids])
        active = set().union(*(paired.requests(edges[i]) for i in ids))
        k = len(paired.read(protocol/d/"attrs_selected.json"))
        u = np.array([k-len(edges[i]["coarse"]) for i in ids])
        for mi, model in enumerate(M):
            record = tab["models"][model]
            check = checks[d][model] = record["check"]
            assert check["overlap"] == 0 and check["max_full_stream_error"] < 1.e-12
            assert check["prompts"] == len(active) and check["pilot_rows"] == len(active)*PILOT
            assert check["used_slots"] == 3*len(ids)*EVAL
            x = np.array(record["rows"])
            assert x.shape == (len(ids), len(HEADER)) and np.isfinite(x).all()
            assert np.max(np.abs(x)) <= 1.00000001 and np.min(x[:, :4]) >= 0.
            p, contrast, target, internal, a, b, c, f = x.T
            np.testing.assert_allclose(p*PILOT, (p*PILOT).round(), atol=1.e-9, rtol=0)
            assert np.all(contrast + 1.e-12 >= 3/u)
            G = target - np.abs(p-t)*contrast
            assert np.all(np.abs(G) <= internal + 1.e-12)
            blocks.append(np.column_stack([np.full(len(ids), di), np.full(len(ids), mi),
                                           np.full(len(ids), 1/len(ids)), target,
                                           internal, G, c-f, a-b]))
    arr = np.vstack(blocks)
    d, m, weights = arr[:, :3].T
    assert arr.shape == (603, 8) and np.isclose(weights.sum(), len(D)*len(M))
    return d, m, weights, arr[:, 3:6], arr[:, 6:], groups, checks


def forecasts(d, m, weights, x, y):
    """Block entire domains and/or teachers. Every fit has an intercept.

    Each retained domain-teacher cell receives the same weight. Primary
    models use one predictor at a time. An exploratory two-feature forecast
    asks if internal discrepancy adds information to the target discrepancy.
    """
    pred = np.full((len(y), 2, len(FOLDS), len(METHODS)), np.nan)
    for col, split in enumerate(FOLDS):
        for di in range(len(D)):
            for mi in range(len(M)):
                test = (d == di) & (m == mi)
                train = np.ones(len(y), bool)
                if split != "teacher":
                    train &= d != di
                if split != "domain":
                    train &= m != mi
                assert not (train & test).any()
                w = weights[train]/weights[train].sum()
                xbar, ybar = w @ x[train], w @ y[train]
                centered = x[train] - xbar
                slopes = (centered.T @ (w[:, None]*y[train]))/(w @ (centered**2))[:, None]
                pred[test, :, col, 0] = ybar
                pred[test, :, col, 1:4] = ybar[None, :, None] + (
                    (x[test]-xbar)[:, None, :] * slopes.T[None, :, :])
                X = centered[:, :2] * np.sqrt(w[:, None])
                Y = (y[train]-ybar) * np.sqrt(w[:, None])
                coef, _, rank_x, _ = np.linalg.lstsq(X, Y, rcond=None)
                assert rank_x == 2
                pred[test, :, col, 4] = ybar + (x[test, :2]-xbar[:2]) @ coef
    assert np.isfinite(pred).all()
    return pred


def rank(a):
    """Average rank for ties."""
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts-1)/2)[inv]


def spearman(a, b):
    return float(np.corrcoef(rank(a.round(12)), rank(b.round(12)))[0, 1])


def summarize(protocol):
    d, m, w, x, y, groups, checks = load(protocol)
    pred = forecasts(d, m, w, x, y)
    # Dimensions are row, outcome, held-out axis, method, loss type.
    err = pred - y[:, :, None, None]
    losses = np.stack([err**2, np.abs(err)], axis=-1)
    aggregate = np.tensordot(w/w.sum(), losses, axes=1)
    draws = np.zeros((B, *aggregate.shape))
    rng = np.random.default_rng(SEED)
    for di, comp in enumerate(groups):
        # Records are ordered by domain, then teacher, then edge.
        vals = losses[d == di].reshape(len(M), len(comp), -1).mean(0)
        labels, inv = np.unique(comp, return_inverse=True)
        k = len(labels)
        mult = rng.multinomial(k, np.full(k, 1/k), size=B)[:, inv]
        local = (mult @ vals)/mult.sum(axis=1, keepdims=True)
        draws += local.reshape(draws.shape)/len(D)
    aggregate[..., 0] **= .5
    draws[..., 0] **= .5

    result = dict(pilot_per_request=PILOT, prefix_per_stream=EVAL, records=len(y),
                  clusters={D[i]: len(np.unique(c)) for i, c in enumerate(groups)},
                  bootstrap=dict(replicates=B, seed=SEED, joint_contrasts=FAMILY,
                                 scope="Request clusters resampled within domains at fixed predictions"),
                  error_contrast="forecast minus comparator; negative favors the first method",
                  scores={}, row_checks=checks)
    assert FAMILY == 120
    for yi, channel in enumerate(("image", "plan")):
        result["scores"][channel] = summary = {
            "mean_gain": float(np.average(y[:, yi], weights=w)),
            "positive": int((y[:, yi] > 0).sum()),
            "folds": {}}
        for fi, fold in enumerate(FOLDS):
            scores = summary["folds"][fold] = {}
            masks = {}
            for di, dm in enumerate(D):
                for mi, model in enumerate(M):
                    if fold == "domain":
                        masks[dm] = d == di
                    elif fold == "teacher":
                        masks[model] = m == mi
                    else:
                        masks[dm+"/"+model] = (d == di) & (m == mi)
            for j, name in enumerate(METHODS):
                record = scores[name] = {"minus": {}}
                for li, metric in enumerate(("rmse", "mae")):
                    record[metric] = float(aggregate[yi, fi, j, li])
                    for k in range(j):
                        contrast = record["minus"].setdefault(METHODS[k], {})
                        val = float(aggregate[yi, fi, j, li]-aggregate[yi, fi, k, li])
                        diff = draws[:, yi, fi, j, li]-draws[:, yi, fi, k, li]
                        contrast[metric] = paired.ci(val, diff)
                        contrast[metric+"_bonf"] = paired.ci(val, diff, .05/FAMILY)
                record["held_out_rmse"] = {
                    label: float(np.sqrt(np.average(err[mask, yi, fi, j]**2, weights=w[mask])))
                    for label, mask in masks.items()}
                if name != "mean":
                    rho = []
                    for di in range(len(D)):
                        for mi in range(len(M)):
                            a = (d == di) & (m == mi)
                            rho.append(spearman(pred[a, yi, fi, j], y[a, yi]))
                    record["mean_within_setting_spearman"] = float(np.mean(rho))
                    record["positive_setting_ranks"] = sum(r > 0 for r in rho)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=Path(__file__).resolve().parents[1]/"code/protocol")
    p.add_argument("--extract", type=Path, help="Experiment root containing repro/")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.extract:
        extract(args.extract, args.protocol)
    result = summarize(args.protocol)
    write(args.output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
