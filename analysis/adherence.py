"""Joint image outcomes and adherence transitions on held-out parent requests.

    python analysis/adherence.py --protocol code/protocol --output out.json
    python analysis/adherence.py --extract ROOT --protocol code/protocol --output out.json

Replay uses NumPy, edge_scores.csv.gz and adherence_scores.csv.gz. Extraction
refreshes the latter from aligned SDXL-Turbo coarse streams and checks the
corresponding plans. Regenerate edge_scores.csv.gz first for a new run.
All image-level transitions are specific to the shared-noise coupling.
"""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import paired
from channel import save
import numpy as np

SCORES = Path(__file__).with_name("adherence_scores.csv.gz")
ARMS = ("_expand", "_dist")
METRICS = ("ex", "lock", "fid")
KINDS = ("stated_only", "omitted_only", "both_kinds")
FLIPS = tuple(f"{direction}_{kind}" for direction in ("gain", "loss") for kind in KINDS)
HEADER = ("domain", "model", "edge", "n", "stated", "omitted", "both_pass", *FLIPS, "both_fail")
SEED = 20261212


def stated(name, value):
    """Whether v2/core.py prompt(..., complete=True) names a requested value."""
    if name in ("Male", "Young"):
        return True
    if name == "No_Beard":
        return value == 0  # "with a beard"
    return value == 1


def design(manifests):
    for d in paired.DOMAINS:
        folder = manifests/d
        edges, _, keep, components = paired.protocol(folder)
        attrs = paired.read(folder/"attrs_selected.json")
        n = 500 if d == "celeba" else 250
        rows = {}
        for i in np.flatnonzero(keep):
            parent = edges[i]["coarse"]
            idx = list(map(int, parent))
            val = np.array(list(parent.values()))
            explicit = np.array([stated(attrs[j], v) for j, v in zip(idx, val)])
            rows[int(i)] = (idx, val, explicit)
        yield d, (n, attrs, components[keep], rows)


def changes(first, second, explicit):
    """Code the failed request using errors on stated fields (1), omitted fields (2), or both (3)."""
    def error_code(correct):
        a = ~correct[:, explicit].all(1)
        b = ~correct[:, ~explicit].all(1)
        return a.astype(int) + 2*b.astype(int)

    a, b = error_code(first), error_code(second)
    # A gain has one failing expansion and a passing joint. A loss reverses this.
    gains = [np.sum((a == j) & (b == 0)) for j in (1, 2, 3)]
    losses = [np.sum((b == j) & (a == 0)) for j in (1, 2, 3)]
    return (np.sum((a == 0) & (b == 0)), *gains, *losses, np.sum((a != 0) & (b != 0)))


def extract(root, manifests, designs):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(HEADER)
    for d, (n, attrs, _, rows) in designs.items():
        suffix = "" if d == "celeba" else "_"+d
        rs = root/"repro"/("results_v2"+suffix)
        runs = root/"repro"/("runs_v2"+suffix)
        assert attrs == paired.read(runs/"attrs_selected.json")
        for name in ("edges_test.json", "edges_validation.json"):
            assert paired.read(rs/name) == paired.read(manifests/d/name)
        for model in paired.LLMS:
            flags = {}
            for arm in ARMS:
                with np.load(rs/f"plans_{model}{arm}.npz") as plans:
                    for i, (idx, val, explicit) in rows.items():
                        plan = plans[f"e{i}_coarse"]
                        assert plan.shape == (n, len(attrs)) and (plan[:, idx] == val).all()
                        path = rs/f"img_{paired.SD}_{model}{arm}"/f"edge{i:03d}.npz"
                        with np.load(path) as f:
                            x = f["dec_coarse"]
                        assert x.shape == plan.shape and np.isin(x, (0, 1)).all()
                        flags[arm, i] = x[:, idx] == val
            for i, (_, _, explicit) in rows.items():
                counts = changes(flags[ARMS[0], i], flags[ARMS[1], i], explicit)
                writer.writerow((d, model, i, n, explicit.sum(), (~explicit).sum(), *counts))
    return gzip.compress(stream.getvalue().encode(), mtime=0)


def load_counts(blob):
    rows = csv.DictReader(io.StringIO(gzip.decompress(blob).decode()))
    assert tuple(rows.fieldnames) == HEADER
    out = {}
    for row in rows:
        key = row["domain"], row["model"], int(row["edge"])
        assert key not in out
        out[key] = np.array([int(row[k]) for k in HEADER[3:]])
    return out


def directions(delta):
    ex, lock, fid = np.moveaxis(delta, -1, 0)
    win = ex < 0
    return {key: int(mask.sum()) for key, mask in {
        "total": np.ones_like(win), "lower_ex": win, "lower_lock": lock < 0,
        "lower_tv": fid < 0, "lower_ex_lock_up": win & (lock > 0),
        "lower_ex_lock_tied": win & (lock == 0), "lower_ex_lock_down": win & (lock < 0),
        "lower_ex_lock_nondecreasing": win & (lock >= 0),
        "lower_ex_and_tv_lock_nondecreasing": win & (lock >= 0) & (fid < 0),
        "strict_improvement_all_three": win & (lock > 0) & (fid < 0)}.items()}


def report(mean, draws):
    """All entries are unscaled. Lock and transition probabilities are fractions."""
    out = {}
    for j, label in enumerate(("ex", "lock", "target_tv")):
        out[label] = {key: paired.ci(mean[k], draws[:, k]) for key, k in
                      (("expansion", j), ("conditional", 3+j), ("delta", 6+j))}
        out[label]["delta_bonf3"] = paired.ci(mean[6+j], draws[:, 6+j], .05/3)
    transitions = {key: paired.ci(mean[k], draws[:, k]) for k, key in enumerate(FLIPS, 9)}
    for key, off in (("gain", 9), ("loss", 12)):
        total = mean[off:off+3].sum()
        boot = draws[:, off:off+3].sum(1)
        transitions[key] = paired.ci(total, boot)
        transitions[key+"_share_stated_only"] = paired.ci(mean[off]/total, draws[:, off]/boot)
    out["transitions"] = transitions
    return out


def aggregate(blocks):
    """Keep each request's three planners together. Sample clusters within domains."""
    rng = np.random.default_rng(SEED)
    means = draws = 0.
    out = {}
    for d, (components, rows) in blocks.items():
        groups, inverse = np.unique(components, return_inverse=True)
        k = len(groups)
        count = rng.multinomial(k, np.full(k, 1/k), size=paired.B)[:, inverse]
        weights = count/count.sum(1, keepdims=True)
        avg = rows.mean(axis=1)
        point, boot = avg.mean(0), weights @ avg
        out[d] = dict(pairs=len(avg), clusters=k, **report(point, boot))
        means += point/len(blocks)
        draws += boot/len(blocks)
    return dict(domains=out, macro=report(means, draws))


def summarize(blob, designs):
    base = paired.load(paired.FILE)
    count = load_counts(blob)
    cols = [3+paired.METRICS.index(k) for k in METRICS]
    full, mixed, profile, settings = {}, {}, {}, {}
    for d, (n, _, components, rows) in designs.items():
        ids = list(rows)
        models = []
        for model in paired.LLMS:
            transitions = []
            for i, (_, _, mask) in rows.items():
                record = count.pop((d, model, i))
                assert tuple(record[:3]) == (n, mask.sum(), (~mask).sum())
                assert record.min() >= 0 and record[3:].sum() == n
                transitions.append(record[3:]/n)
            rates = np.array(transitions)
            arms = []
            for j, suffix in enumerate(ARMS):
                x = base[d, paired.SD, n, model+suffix]
                assert np.array_equal(np.flatnonzero(x[:, 1]), ids)
                assert np.array_equal(x[ids, 2], components)
                scores = x[ids][:, cols]
                # Both pass, plus cases in which only this arm passes.
                start = 4 if j == 0 else 1
                expected = rates[:, 0] + rates[:, start:start+3].sum(1)
                np.testing.assert_allclose(scores[:, 1], expected, rtol=0, atol=1e-14)
                arms.append(scores)
            delta = arms[1]-arms[0]
            settings.setdefault(d, {})[model] = directions(delta)
            models.append(np.column_stack((*arms, delta, rates[:, 1:7])))
        x = np.stack(models, axis=1)
        both = np.array([mask.any() and not mask.all() for _, _, mask in rows.values()])
        profile[d] = dict(stated_only=sum(bool(m.all()) for _, _, m in rows.values()),
                          omitted_only=sum(not m.any() for _, _, m in rows.values()),
                          mixed=int(both.sum()))
        full[d] = components, x
        mixed[d] = components[both], x[both]
    assert not count
    changes_by_pair = np.concatenate([x[:, :, 6:9] for _, x in full.values()])
    changes_by_setting = np.concatenate([x[:, :, 6:9].mean(0) for _, x in full.values()])
    return dict(delta="conditional minus expansion", replicates=paired.B, seed=SEED,
                planner_pairs=directions(changes_by_pair), settings=directions(changes_by_setting),
                planner_pairs_by_setting=settings, request_types=profile,
                all=aggregate(full), mixed=aggregate(mixed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=paired.HERE.parent/"code/protocol")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    designs = dict(design(args.protocol))
    blob = extract(args.extract, args.protocol, designs) if args.extract else SCORES.read_bytes()
    result = summarize(blob, designs)
    if args.extract:
        save(SCORES, blob)
    save(args.output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
