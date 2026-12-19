"""Describe three matched SDXL-Turbo noise schedules at fixed plans.

Offline replay (NumPy, paired.py, channel.py, manifests and scalar scores):
  python analysis/seed_stats.py --protocol code/protocol --output out.json

Refresh the scores from decoded panels and benchmark training labels:
  python analysis/seed_stats.py --extract "$NEW" --root "$MQJ_ROOT" \
    --protocol code/protocol --output "$NEW/seed_stats.json"

Optional separate check of the estimators on historical decodings:
  python analysis/seed_stats.py --archive "$RUN" --root "$MQJ_ROOT" \
    --protocol code/protocol

The archive check does not write files or include another schedule. A run
with --extract writes only the compressed per-request summaries and JSON.
Three schedules share fixed plans, branches and fitted models. Within each
schedule the renderer can share noise across requests, planners and methods.
We describe the three paired realizations without pretending that settings,
prefixes or repeated measurements are independent experiments.
"""
import argparse
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import paired
from channel import save

HERE = Path(__file__).resolve().parent
FILE = HERE/"seed_stats_scores.json.gz"
DOMAINS, MODELS = paired.DOMAINS, paired.LLMS
ARMS = ("expansion", "conditional", "center", "pooled")
METRICS = ("ex", "lock", "s2", "fid", "target")
WINDOWS = (250, 25)
STREAMS = ("coarse", "mix1", "mix2")
SCHEDULES = 3
# Differences are always first method minus second. Include the reverse of
# conditional-expansion to give all three differences from conditional directly.
CONTRASTS = ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2), (0, 1))
TOL = 1.e-12


def write(path, data):
    for trial in range(60):
        try:
            save(path, data)
            return
        except OSError as e:
            if trial == 59 or e.errno not in (28, 122):
                raise
            time.sleep(5)


def benchmark(root, folder, domain):
    """Generate exactly the retained requests and empirical triple laws."""
    edges, _, keep, _ = paired.protocol(folder)
    attrs = paired.read(folder/"attrs_selected.json")
    train = paired.train(root, domain, attrs)
    assert train.shape[1] == len(attrs)
    for i in np.flatnonzero(keep):
        e = edges[i]
        cols = list(map(int, e["coarse"]))
        values = list(e["coarse"].values())
        rows = train[(train[:, cols] == values).all(1)]
        assert len(rows) == e["support"] and abs(rows[:, e["refinement_factor"]].mean()-e["q_r1"]) < TOL
        triples = np.array(list(combinations(sorted(set(range(len(attrs)))-set(cols)), 3)))
        # Use integer target counts before dividing once by support.
        counts = sum(np.rint(paired.hist(part, triples)*len(part)).astype(np.int64)
                     for part in np.array_split(rows, 1+len(rows)//2048))
        assert np.all(counts.sum(1) == len(rows))
        yield int(i), (cols, values, triples, counts/len(rows))


def score(streams, reference):
    """Two nested prefix scores. Each arm and schedule is evaluated separately.

    C, U and V are counts for the parent and two target-weighted mixtures.
    The squared scores use the previously published distinct-row correction.
    Under fixed plans its interpretation is descriptive.
    """
    cols, values, triples, target = reference
    a, b, c = triples.T
    offsets = 8*np.arange(len(triples))
    ids = 4*streams[:, :, a] + 2*streams[:, :, b] + streams[:, :, c] + offsets
    lock = (streams[0][:, cols] == values).all(1)
    scores = []
    for n in WINDOWS:
        C, U, V = (np.bincount(x[:n].ravel(), minlength=target.size).reshape(-1, 8)
                   for x in ids)
        ex = (np.abs(C-U)-np.abs(U-V)).sum()/(2*n*len(triples))
        cc = (np.sum(C*C, axis=1)-n)/(n*(n-1))
        s2 = (cc + np.sum(U*V-C*(U+V), axis=1)/n**2).mean()
        fid = np.abs(C/n-target).sum()/(2*len(triples))
        squared = (cc + np.sum(target*(target-2*C/n), axis=1)).mean()
        scores.append([ex, lock[:n].mean(), s2, fid, squared])
    return scores


def validate_panel(panel, expected_ids, k):
    ids, decoded = panel["ids"], panel["decoded"]
    assert ids.ndim == 1 and ids.dtype.kind in "iu"
    np.testing.assert_array_equal(ids, expected_ids)
    expected = (SCHEDULES, len(ids), len(MODELS), len(ARMS), len(STREAMS), WINDOWS[0], k)
    if decoded.shape != expected or decoded.dtype != np.uint8 or decoded.max() > 1:
        raise ValueError(f"Expected binary uint8 panel {expected}, got {decoded.shape} {decoded.dtype}")
    return decoded


def extract(source, root, protocol):
    records = dict(windows=WINDOWS, schedules=SCHEDULES, models=MODELS, arms=ARMS,
                   metrics=METRICS, streams=STREAMS, domains={})
    for domain in DOMAINS:
        folder = protocol/domain
        attrs = paired.read(folder/"attrs_selected.json")
        _, _, keep, _ = paired.protocol(folder)
        ids = np.flatnonzero(keep)
        with np.load(source/"panels"/(domain+".npz")) as panel:
            decoded = validate_panel(panel, ids, len(attrs))
        values = np.full((len(WINDOWS), SCHEDULES, len(ids), len(MODELS), len(ARMS), len(METRICS)), np.nan)
        for j, (i, ref) in enumerate(benchmark(root, folder, domain)):
            assert ids[j] == i
            for h, m, arm in np.ndindex(SCHEDULES, len(MODELS), len(ARMS)):
                values[:, h, j, m, arm] = score(decoded[h, j, m, arm], ref)
        assert np.isfinite(values).all()
        records["domains"][domain] = dict(ids=ids.tolist(), scores=values.tolist())
        print(f"{domain} scored {len(ids)} pairs x {len(MODELS)} planners x {SCHEDULES} schedules", flush=True)
    raw = json.dumps(records, allow_nan=False, separators=(",", ":")).encode()
    return gzip.compress(raw, mtime=0)


def summaries(x):
    """Input [schedule, metric]. SD uses two degrees of freedom."""
    assert x.shape == (SCHEDULES, len(METRICS))
    return {name: dict(by_schedule=v.tolist(), mean=float(v.mean()), sd=float(v.std(ddof=1)),
                       min=float(v.min()), max=float(v.max()))
            for name, v in zip(METRICS, x.T)}


def differences(x):
    return {ARMS[i]+"_minus_"+ARMS[j]: x[..., i, :]-x[..., j, :] for i, j in CONTRASTS}


def report(x):
    """Input [schedule, arm, metric], retaining pairing before computing SD."""
    levels = {arm: summaries(x[:, i]) for i, arm in enumerate(ARMS)}
    contrasts = {name: summaries(delta) for name, delta in differences(x).items()}
    return dict(levels=levels, contrasts=contrasts)


def directions(grid):
    """12 settings x 3 schedules. Counts only, no inference on these signs."""
    output = {}
    for name, delta in differences(grid).items():
        output[name] = {}
        for k, metric in enumerate(METRICS):
            x = delta[..., k].reshape(SCHEDULES, -1)
            assert x.shape == (SCHEDULES, len(DOMAINS)*len(MODELS))
            result = {}
            tests = {"lower": lambda v: v < -TOL, "higher": lambda v: v > TOL,
                     "tied": lambda v: np.abs(v) <= TOL}
            for label, test in tests.items():
                mask = test(x)
                result[label] = dict(total=int(mask.sum()), by_schedule=mask.sum(1).tolist(),
                                     all_schedules=int(mask.all(0).sum()),
                                     after_averaging=int(test(x.mean(0)).sum()))
            assert sum(z["total"] for z in result.values()) == x.size
            output[name][metric] = result
    return output


def replay(blob, protocol):
    raw = json.loads(gzip.decompress(blob))
    assert tuple(raw["windows"]) == WINDOWS and raw["schedules"] == SCHEDULES
    assert tuple(raw["models"]) == MODELS and tuple(raw["arms"]) == ARMS
    assert tuple(raw["metrics"]) == METRICS and tuple(raw["streams"]) == STREAMS
    result = dict(schedules=SCHEDULES, models=MODELS, arms=ARMS, metrics=METRICS,
                  pairs={}, windows={}, interpretation=dict(
        design="Fixed plans, fitted systems and branches. Only the diffusion noise schedule changes.",
        dependence="Within a schedule some noise is reused across conditions. Comparisons pair entire schedules, not necessarily individual draws. No tests or intervals.",
        windows="First 25 positions are newly rendered and nested within the 250. The latter includes reused renders.",
        weights="Equal pairs within each domain, equal planners and equal domains.",
        sd="Sample SD across three schedules. Contrasts use paired differences before computing SD.",
        directions="36 setting-schedule cells. Per schedule, unanimous and schedule-average counts use 12 settings. Ties within 1e-12.",
        ex="Target ExLCI on decoded triples. Lower favors the first method.",
        lock="All requested parent bits agreed. Higher favors the first method.",
        s2="Squared discrepancy of the parent and target mixture, distinct-row estimate.",
        fid="Triple TV of decoded parent to target empirical labels.",
        target="Squared distance of decoded parent to target empirical labels, distinct-row estimate."))
    cells = []
    for d in DOMAINS:
        _, _, keep, _ = paired.protocol(protocol/d)
        tab = raw["domains"][d]
        assert tab["ids"] == np.flatnonzero(keep).tolist()
        n_pairs = result["pairs"][d] = int(keep.sum())
        scores = np.asarray(tab["scores"])
        expected = (len(WINDOWS), SCHEDULES, n_pairs, len(MODELS), len(ARMS), len(METRICS))
        assert scores.shape == expected and np.isfinite(scores).all()
        for j, n in enumerate(WINDOWS):
            lock, fid = scores[j, ..., 1], scores[j, ..., 3]
            assert lock.min() >= 0 and lock.max() <= 1 and fid.min() >= 0 and fid.max() <= 1+TOL
            np.testing.assert_allclose(lock*n, (lock*n).round(), atol=TOL, rtol=0)
        cells.append(scores.mean(2))
    assert sum(result["pairs"].values()) == 201
    # Dimensions are window, schedule, domain, planner, method and metric.
    combined = np.stack(cells, axis=2)
    for n, grid in zip(WINDOWS, combined):
        domains, settings, models = {}, {}, {}
        for i, d in enumerate(DOMAINS):
            domains[d] = report(grid[:, i].mean(1))
            settings[d] = {m: report(grid[:, i, j]) for j, m in enumerate(MODELS)}
        for j, m in enumerate(MODELS):
            models[m] = report(grid[:, :, j].mean(1))
        result["windows"][str(n)] = dict(macro=report(grid.mean((1, 2))),
            directions=directions(grid), domains=domains, models=models, settings=settings)
    return result


def display(result):
    for n, data in result["windows"].items():
        macro = data["macro"]
        print(f"\nFirst {n} positions per stream, mean (SD) across three schedules")
        print(f"{'Level or difference':30s}"+"".join(f"{m:>17s}" for m in METRICS))
        for name, row in {**macro["levels"], **macro["contrasts"]}.items():
            print(f"{name:30s}"+"".join(f"{v['mean']:9.4f} ({v['sd']:.4f})" for v in row.values()))
        print("Settings with lower ExLCI in each schedule (of 12) and in all cells (of 36)")
        for name, row in data["directions"].items():
            z = row["ex"]["lower"]
            print(f"{name:30s} {z['by_schedule']}   {z['total']}/36")


def archive_check(root, archive, protocol):
    """Evaluate the same estimators independently on the published old streams."""
    full = json.loads(gzip.decompress((HERE/"center_scores.json.gz").read_bytes()))
    small = json.loads(gzip.decompress((HERE/"crossrender_scores.json.gz").read_bytes()))
    old_arms = ("center", "pooled", "conditional", "expansion")
    old_metrics = ("teacher", "target", "ex", "lock", "s2", "fid")
    assert full["n"] == 250 and tuple(full["arms"]) == old_arms and tuple(full["scores"]) == old_metrics
    indices = [old_metrics.index(m) for m in METRICS]
    maximum, checked = 0., 0
    for d in DOMAINS:
        full_d = full["domains"][d]
        assert full_d["ids"] == small[d]["ids"]
        count = len(full_d["ids"])
        expected = np.asarray(full_d["scores"])[..., :24].reshape(count, len(MODELS), 4, 6)
        short = np.asarray(small[d]["scores"])
        assert short.shape == (count, len(MODELS), 3, 6)
        base = root/"repro"/("results_v2" if d == "celeba" else "results_v2_"+d)
        for j, (i, ref) in enumerate(benchmark(root, protocol/d, d)):
            assert i == full_d["ids"][j]
            for m, model in enumerate(MODELS):
                for k, arm in enumerate(old_arms):
                    filename = f"edge{i:03d}.npz"
                    if arm == "center" or (arm == "pooled" and d != "celeba"):
                        with np.load(archive/(arm+"_images")/d/model/filename) as f:
                            streams = f["decoded"][:, :250]
                    else:
                        suffix = dict(conditional="_dist", expansion="_expand", pooled="-pooled_dist")[arm]
                        with np.load(base/("img_sdxl-turbo_"+model+suffix)/filename) as f:
                            streams = np.stack([f["dec_"+s][:250] for s in STREAMS])
                    assert streams.shape[:2] == (3, 250) and np.isin(streams, (0, 1)).all()
                    observed = np.asarray(score(streams.astype(np.uint8), ref))
                    baseline = [expected[j, m, k, indices]]
                    if k:  # There was no published n=25 center score.
                        baseline.append(short[j, m, k-1, indices])
                    error = np.abs(observed[:len(baseline)]-baseline)
                    if not np.all(error <= TOL):
                        raise ValueError(f"Archive mismatch at {d} {i} {model} {arm}: {error}")
                    maximum = max(maximum, float(error.max()))
                    checked += error.size
    assert checked == 201*len(MODELS)*7*len(METRICS)
    print(f"Verified {checked} archived values. Maximum absolute difference {maximum:.3g}.")


def main():
    parser = argparse.ArgumentParser(description="Describe matched changes across three diffusion noise schedules.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract", type=Path, help="directory containing panels/{domain}.npz")
    mode.add_argument("--archive", type=Path, help="check historical center_images/ and pooled_images/ only")
    parser.add_argument("--root", type=Path, help="project root containing data/ and repro/")
    parser.add_argument("--protocol", type=Path, default=HERE.parent/"code"/"protocol")
    parser.add_argument("--output", type=Path, help="write the summary JSON")
    args = parser.parse_args()
    if (args.archive or args.extract) and not args.root:
        parser.error("--root is required for --archive and --extract")
    if args.archive:
        if args.output:
            parser.error("--archive is a read-only check, omit --output")
        archive_check(args.root, args.archive, args.protocol)
        return
    if not args.output:
        parser.error("--output is required for extraction and offline replay")
    blob = extract(args.extract, args.root, args.protocol) if args.extract else FILE.read_bytes()
    result = replay(blob, args.protocol)
    if args.extract:
        write(FILE, blob)
    write(args.output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    display(result)


if __name__ == "__main__":
    main()
