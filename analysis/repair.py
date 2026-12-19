"""Cross-fitted variational evidence for local teacher distortion.

    python analysis/repair.py --protocol code/protocol --output out.json
    python analysis/repair.py --extract ROOT --output out.json

ROOT contains repro/results_v2* with accepted planner test pools. Extraction
refreshes repair_scores.csv.gz with scalar sums, counts and classifier ranges.
The release supports replay with Python and NumPy, without original records.
The estimand is a witness to a local KL cost for each request pair. It does
not estimate the minimum of the global training objective.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import paired
import numpy as np

SCORES = Path(__file__).with_name("repair_scores.csv.gz")
HEADER = ("domain", "model", "edge", "component", "split", "fold", "branch", "n",
          "fit_parent", "test_parent", "parent_log_sum", "child_log_sum", "child_log_range")
SPLITS = ("halves", "outer_quarters")


def key(ev):
    return tuple(sorted((int(k), int(v)) for k, v in ev.items()))


def branch_score(a, b, x, y, cells):
    """Learn with parent stratum a, child b. Evaluate on held-out stratum x and child y."""
    n, m = len(b), len(a)
    assert n == len(y) > 0
    ac = np.bincount(a, minlength=cells)
    bc = np.bincount(b, minlength=cells)
    # Give the child histogram total mass m, then add one count per label and cell.
    # Both scores vanish when m=0, including for an unseen parent branch.
    h = np.clip((ac + 1) / (ac + bc*(m/n) + 2), .05, .95)
    child_log = np.log(2*(1-h))
    return [n, m, len(x), np.log(2*h[x]).sum(), child_log[y].sum(), np.ptp(child_log)]


def score_edge(rows, edge):
    parent = rows[0]
    n, k = parent.shape
    r = int(edge["refinement_factor"])
    cols = sorted(set(range(k)) - set(map(int, edge["coarse"])) - {r})
    # r selects the branch, it is never an input to the classifier.
    ids = [x[:, cols] @ (1 << np.arange(len(cols))) for x in rows]
    cells = 1 << len(cols)
    for label, size in zip(SPLITS, (n//2, n//4)):
        ends = (slice(0, size), slice(n-size, n))
        for fold, train in enumerate(ends):
            test = ends[1-fold]
            for v in (0, 1):
                a = ids[0][train][parent[train, r] == v]
                x = ids[0][test][parent[test, r] == v]
                b, y = ids[1+v][train], ids[1+v][test]
                yield [label, fold, v, *branch_score(a, b, x, y, cells)]


def extract(root):
    for d in paired.DOMAINS:
        rs = root / "repro" / ("results_v2" if d == "celeba" else "results_v2_" + d)
        edges, _, keep, groups = paired.protocol(rs)
        n = 1000 if d == "celeba" else 500
        for model in paired.LLMS:
            with np.load(rs / f"llm_plans_{model}_test.npz") as z:
                names = {key(json.loads(s)): s for s in z.files}
                for i in np.flatnonzero(keep):
                    edge = edges[i]
                    ev = {int(k): v for k, v in edge["coarse"].items()}
                    r = edge["refinement_factor"]
                    rows = []
                    for request in (ev, ev | {r: 0}, ev | {r: 1}):
                        x = z[names[key(request)]][:n]
                        assert len(x) == n and np.isin(x, (0, 1)).all()
                        assert all(np.all(x[:, j] == v) for j, v in request.items())
                        rows.append(x)
                    for result in score_edge(rows, edge):
                        yield [d, model, i, groups[i], *result]


def edge_evidence(records):
    """Average the two fold scores without truncating negative observations."""
    assert set(records) == {(f, v) for f in (0, 1) for v in (0, 1)}
    total = np.zeros(2)
    for f in (0, 1):
        raw = correction = 0.
        count = 0
        for v in (0, 1):
            n, m, k, parent, child, span = records[f, v]
            assert 0 <= m <= n and 0 <= k <= n
            assert records[1-f, v][:3] == (n, k, m)
            assert 0 <= span <= np.log(19)+1e-10
            if m == 0:
                assert parent == child == span == 0
            raw += parent/n + (k/n)*(child/n)
            # Protect against within-fold covariance between the estimated parent
            # branch frequency and the mean of the child log scores.
            correction += span/(4*n)
            count += k
        assert count == n
        total += [raw, correction]
    raw, correction = total/2
    return [raw - correction, raw, correction]


def replay(protocol=None):
    groups = {d: {} for d in paired.DOMAINS}
    checks = {d: paired.protocol(protocol/d) for d in groups} if protocol else {}
    with gzip.open(SCORES, "rt") as stream:
        for row in csv.DictReader(stream):
            d, model, split = row["domain"], row["model"], row["split"]
            i, g, f, v, n, m, k = [int(row[j]) for j in HEADER[2:4] + HEADER[5:10]]
            assert model in paired.LLMS and split in SPLITS
            assert n == (1000 if d == "celeba" else 500)//(2 if split == "halves" else 4)
            if protocol:
                _, _, keep, components = checks[d]
                assert keep[i] and components[i] == g
            data = groups[d].setdefault(i, {"component": g})
            assert data["component"] == g
            item = data.setdefault((model, split), {})
            assert (f, v) not in item
            item[f, v] = (n, m, k, *[float(row[x]) for x in HEADER[-3:]])
    out = {}
    for d, edges in groups.items():
        ids = sorted(edges)
        if protocol:
            assert ids == np.flatnonzero(checks[d][2]).tolist()
        components = np.array([edges[i]["component"] for i in ids])
        weights = paired.weights(components)
        result = {"pairs": len(ids), "components": len(set(components))}
        for label in SPLITS:
            result[label] = {}
            for model in paired.LLMS:
                x = np.array([edge_evidence(edges[i][model, label]) for i in ids])
                assert np.isfinite(x).all()
                draws = weights @ x[:, 0]
                mean, raw, correction = x.mean(axis=0)
                result[label][model] = {
                    "nats": paired.ci(mean, draws),
                    "nats_bonf12": paired.ci(mean, draws, .05/12),
                    "raw_mean": float(raw), "mean_covariance_allowance": float(correction),
                    "positive_pairs": int((x[:, 0] > 0).sum())}
        out[d] = result
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("repair.json"))
    args = parser.parse_args()
    if args.extract:
        rows = list(extract(args.extract))
        with gzip.open(SCORES, "wt") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(rows)
    result = replay(args.protocol)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
