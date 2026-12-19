"""Descriptive two-way analysis of crossed fit seeds and diffusion schedules.

From the revision directory, using the released per-request scores and manifests:
  python analysis/crossed_stats.py --protocol code/protocol --output out.json

Rebuild from the merged binary panels and labels, after seed_stats.py:
  python analysis/crossed_stats.py --extract "$NEW" --root "$MQJ_ROOT" \
    --protocol code/protocol --workers 4 --output "$NEW/crossed_stats.json"

The default budget is 250 draws per stream. Use --n 100 on both commands for
the smaller budget. Its compressed file is separate. The earlier expansion
panels are verified against every fit when present next to the crossed panels.
At n=250 both extraction and replay also require seed_stats_scores.json.gz
and compare every expansion metric. Its 25- and 250-draw windows cannot
verify a 100-draw score.

The unit of comparison is the complete panel, paired by fit and schedule.
Cases, arms and planners may share noise. A single observation per crossed
cell precludes separating fit-by-schedule interaction from residual variation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import paired
import seed_stats as ss

HERE = Path(__file__).resolve().parent
FITS = 5
H = ss.SCHEDULES
D, M, A, Q = map(len, (ss.DOMAINS, ss.MODELS, ss.ARMS, ss.METRICS))
assert ss.ARMS == ("expansion", "conditional", "center", "pooled")
assert ss.METRICS == ("ex", "lock", "s2", "fid", "target")


def score_file(n):
    suffix = "" if n == 250 else f"_{n}"
    return HERE/f"crossed_stats_scores{suffix}.json.gz"


def score(x, ref):
    """Same five estimators as seed_stats.py, with a single selected budget."""
    if x.shape[1] == ss.WINDOWS[0]:
        return ss.score(x, ref)[0]
    # Variable-budget counterpart. The unused leave-out statistic is ignored.
    cols, values, triples, target = ref
    ex, _, _, _, s2, lock, fid = paired.metrics(x, triples, slice(None), target, cols, values)
    c = paired.hist(x[0], triples)
    squared = (((c-target)**2).sum(1)-(1-(c*c).sum(1))/(len(x[0])-1)).mean()
    return ex, lock, s2, fid, squared


def validate(x, ids, keep, k, n, crossed):
    assert ids.ndim == 1 and ids.dtype.kind in "iu"
    np.testing.assert_array_equal(ids, np.flatnonzero(keep))
    shape = (H, len(ids), M, A, len(ss.STREAMS), x.shape[-2], k)
    if crossed:
        shape = (FITS, *shape)
    if x.shape != shape or x.shape[-2] not in (100, 250) or n > x.shape[-2]:
        raise ValueError(f"Panel shape {x.shape} incompatible with {shape} at budget {n}")
    if x.dtype != np.uint8 or x.max() > 1:
        raise ValueError("Expected binary uint8 panel")
    return x[..., :n, :]


def extract_domain(job):
    source, root, protocol, d, n = job
    _, _, keep, _ = paired.protocol(protocol/d)
    k = len(paired.read(protocol/d/"attrs_selected.json"))
    folder = source/"panels"
    with np.load(folder/f"{d}_crossed.npz") as z:
        ids = z["ids"]
        x = validate(z["decoded"], ids, keep, k, n, True)
    # Expansion does not depend on fitting. Match its complete decoded streams.
    for f in range(1, FITS):
        if not np.array_equal(x[0, :, :, :, 0], x[f, :, :, :, 0]):
            raise ValueError(f"Expansion changed across fit seeds in {d}")
    old = folder/f"{d}.npz"
    checked = old.exists()
    if checked:
        with np.load(old) as z:
            original = validate(z["decoded"], z["ids"], keep, k, n, False)
        if not np.array_equal(x[0, :, :, :, 0], original[:, :, :, 0]):
            raise ValueError(f"Expansion differs from the fixed-plan panel for {d}")
        del original

    values = np.full((FITS, H, len(ids), M, A, Q), np.nan)
    total = np.zeros((FITS, H, M, A, Q))
    count = 0
    for j, (i, ref) in enumerate(ss.benchmark(root, protocol/d, d)):
        assert ids[j] == i
        for h, m in np.ndindex(H, M):
            values[:, h, j, m, 0] = score(x[0, h, j, m, 0], ref)
            for f in range(FITS):
                for a in range(1, A):
                    values[f, h, j, m, a] = score(x[f, h, j, m, a], ref)
        total += values[:, :, j]
        count += 1
    assert count == len(ids) and np.isfinite(total).all()
    print(f"{d} scored {count} requests. Fixed-plan expansion panel checked: {checked}", flush=True)
    return d, dict(ids=ids.tolist(), checked_prior=checked, scores=(total/count).tolist(),
                   request_scores=values.tolist())


def extract(source, root, protocol, n, workers):
    jobs = [(source, root, protocol, d, n) for d in ss.DOMAINS]
    raw = dict(n=n, fits=FITS, schedules=H, models=ss.MODELS, arms=ss.ARMS,
               metrics=ss.METRICS, streams=ss.STREAMS,
               averaging="Mean over all listed pair IDs within domain.",
               axes=["fit", "schedule", "model", "arm", "metric"],
               request_axes=["fit", "schedule", "id", "model", "arm", "metric"])
    if workers == 1:
        raw["domains"] = dict(map(extract_domain, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, D)) as pool:
            raw["domains"] = dict(pool.map(extract_domain, jobs))
    payload = json.dumps(raw, allow_nan=False, separators=(",", ":")).encode()
    return gzip.compress(payload, mtime=0)


def summarize(y):
    """One value per fit-schedule cell. Unreplicated balanced sum of squares."""
    assert y.shape == (FITS, H)
    z = y-y[0, 0]
    centered = z-z.mean()
    fit_means, schedule_means = y.mean(1), y.mean(0)
    fit = (z-z[:1]).mean(1, keepdims=True)
    fit -= fit.mean()
    schedule = (z-z[:, :1]).mean(0, keepdims=True)
    schedule -= schedule.mean()
    residual = centered-fit-schedule
    total = float(np.sum(centered**2))
    components = dict(fit=H*np.sum(fit**2), schedule=FITS*np.sum(schedule**2),
                      residual=np.sum(residual**2))
    assert np.isclose(sum(components.values()), total, rtol=1e-10, atol=1e-24)
    varying = float(np.ptp(y)) > ss.TOL
    decomposition = {k: dict(ss=float(s), rms=float(np.sqrt(s/y.size)),
                             share=float(s/total) if varying else None)
                     for k, s in components.items()}
    return dict(by_cell=y.tolist(), by_fit=fit_means.tolist(), by_schedule=schedule_means.tolist(),
                mean=float(y.mean()), min=float(y.min()), max=float(y.max()), sd=float(z.std(ddof=1)),
                total_ss=total, decomposition=decomposition)


def report(grid):
    assert grid.shape == (FITS, H, A, Q)

    def row(x):
        return {m: summarize(x[..., j]) for j, m in enumerate(ss.METRICS)}

    return dict(levels={a: row(grid[:, :, i]) for i, a in enumerate(ss.ARMS)},
                contrasts={name: row(delta) for name, delta in ss.differences(grid).items()})


def directions(grid):
    """Count signs before any averaging over fits and schedules, then separately after."""
    out = {}
    tests = dict(lower=lambda z: z < -ss.TOL, higher=lambda z: z > ss.TOL,
                 tied=lambda z: np.abs(z) <= ss.TOL)
    for name, diff in ss.differences(grid).items():
        out[name] = {}
        for j, metric in enumerate(ss.METRICS):
            y = diff[..., j]
            assert y.shape == (FITS, H, D, M)
            signs = {}
            for sign, test in tests.items():
                b = test(y)
                settings = b.sum((0, 1))
                signs[sign] = dict(
                    total=int(b.sum()), by_cell=b.sum((2, 3)).tolist(),
                    by_fit=b.sum((1, 2, 3)).tolist(), by_schedule=b.sum((0, 2, 3)).tolist(),
                    by_setting={d: dict(zip(ss.MODELS, v.tolist())) for d, v in zip(ss.DOMAINS, settings)},
                    all_cells=int((settings == FITS*H).sum()),
                    after_averaging=int(test(y.mean((0, 1))).sum()),
                    macro_cells=int(test(y.mean((2, 3))).sum()))
            assert sum(s["total"] for s in signs.values()) == y.size
            out[name][metric] = signs
    return out


def request_directions(rows):
    """Describe 201 pairs x three planners. Each case contributes 15 paired changes."""
    n = rows.shape[2]
    assert rows.shape == (FITS, H, n, A, Q)

    def criteria(diff):
        lower = diff[..., 0] < -ss.TOL
        lock = diff[..., 1] >= -ss.TOL
        tv = diff[..., 3] <= ss.TOL
        return dict(ex_lower=lower, ex_lock=lower & lock, ex_tv=lower & tv,
                    ex_lock_tv=lower & lock & tv)

    output = {}
    for name, diff in ss.differences(rows).items():
        # Apply every inequality to the same case and cell. Separately assess
        # the inequalities on each case's metric changes averaged over cells.
        after = criteria(diff.mean((0, 1)))
        out = {}
        for event, mask in criteria(diff).items():
            counts = mask.sum((0, 1))
            hist = np.bincount(counts, minlength=FITS*H+1)
            assert hist.sum() == n and hist[-1] <= after[event].sum()
            out[event] = dict(by_cell=mask.sum(2).tolist(), all_cells=int(hist[-1]),
                              after_averaging=int(after[event].sum()),
                              count_histogram=hist.tolist())
        output[name] = out
    return output


def expansion_reference(n):
    """The fixed-plan archive supplies a 250-draw comparison, but no 100-draw window."""
    if n != 250:
        return None
    if not ss.FILE.is_file():
        raise FileNotFoundError(f"Missing {ss.FILE}. Extract the fixed panels with seed_stats.py first.")
    fixed = json.loads(gzip.decompress(ss.FILE.read_bytes()))
    assert tuple(fixed["windows"]) == ss.WINDOWS and fixed["schedules"] == H
    assert tuple(fixed["models"]) == ss.MODELS and tuple(fixed["arms"]) == ss.ARMS
    assert tuple(fixed["metrics"]) == ss.METRICS and tuple(fixed["streams"]) == ss.STREAMS
    return fixed["domains"]


def verify_requests(d, n, data, means, fixed):
    """Check every score mean, fit-invariant expansion and aligned reference row."""
    values = np.asarray(data["request_scores"])
    size = len(data["ids"])
    assert values.shape == (FITS, H, size, M, A, Q) and np.isfinite(values).all()
    lock, tv = values[..., 1], values[..., 3]
    assert lock.min() >= 0 and lock.max() <= 1 and tv.min() >= 0 and tv.max() <= 1+ss.TOL
    np.testing.assert_allclose(lock*n, np.rint(lock*n), rtol=0, atol=ss.TOL)
    np.testing.assert_allclose(values.mean(2), means, rtol=0, atol=ss.TOL,
                               err_msg=f"{d} stored means do not match request scores")
    base = values[..., 0, :]
    np.testing.assert_array_equal(base, np.broadcast_to(base[0], base.shape),
                                  err_msg=f"{d} individual expansion scores vary across fits")
    if fixed is not None:
        assert fixed[d]["ids"] == data["ids"]
        previous = np.asarray(fixed[d]["scores"][ss.WINDOWS.index(n)])
        assert previous.shape == (H, size, M, A, Q)
        np.testing.assert_array_equal(base[0], previous[..., 0, :],
                                      err_msg=f"{d} expansion differs from seed_stats scores")
    return values.reshape(FITS, H, size*M, A, Q)


def replay(blob, protocol, n):
    raw = json.loads(gzip.decompress(blob))
    assert raw["fits"] == FITS and raw["schedules"] == H and raw["n"] == n
    assert tuple(raw["models"]) == ss.MODELS and tuple(raw["arms"]) == ss.ARMS
    assert tuple(raw["metrics"]) == ss.METRICS and tuple(raw["streams"]) == ss.STREAMS
    fixed = expansion_reference(n)
    pairs, checked, means, requests = {}, {}, [], []
    for d in ss.DOMAINS:
        data = raw["domains"][d]
        _, _, keep, _ = paired.protocol(protocol/d)
        assert data["ids"] == np.flatnonzero(keep).tolist()
        pairs[d], checked[d] = len(data["ids"]), data["checked_prior"]
        x = np.asarray(data["scores"])
        assert x.shape == (FITS, H, M, A, Q) and np.isfinite(x).all()
        assert (x[:, :, :, 0] == x[0, :, :, 0]).all()
        lock, fid = x[..., 1], x[..., 3]
        assert lock.min() >= 0 and lock.max() <= 1 and fid.min() >= 0 and fid.max() <= 1+ss.TOL
        counts = lock*n*pairs[d]
        np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-9)
        requests.append(verify_requests(d, n, data, x, fixed))
        means.append(x)
    assert sum(pairs.values()) == 201
    cases = np.concatenate(requests, axis=2)
    assert cases.shape[2] == 603
    # [fit, schedule, domain, planner, arm, metric]
    grid = np.stack(means, axis=2)
    macro = report(grid.mean((2, 3)))
    domains, settings = {}, {}
    for i, d in enumerate(ss.DOMAINS):
        domains[d] = report(grid[:, :, i].mean(2))
        settings[d] = {m: report(grid[:, :, i, j]) for j, m in enumerate(ss.MODELS)}
    models = {m: report(grid[:, :, :, j].mean(2)) for j, m in enumerate(ss.MODELS)}
    detail = dict(
        design="Five fits crossed with three noise schedules. Branches and inverse-CDF uniforms are fixed.",
        dependence="Expansion is constant across fits. Shared draws within a panel induce dependence. No inference.",
        weights="Equal pairs in each domain. Equal-weight planners and domains within each cell, then equal cells.",
        units="Each by_cell matrix has fits in rows and schedules in columns. Contrasts are first minus second.",
        metrics="ex = ExLCI, lock = parent adherence, s2 = squared inconsistency, fid = target TV, target = squared target distance. Only lock favors larger values.",
        sd="Sample SD across 15 paired panel values with divisor 14. No independence assumption for interpretation.",
        decomposition="Centered sum of squares. Fit SS is 3 times the squared deviations of row means summed over fits. Schedule SS analogously weights column means by 5. Residual includes interaction and unresolved variation.",
        scale="RMS is sqrt(component SS / 15). Shares divide by total SS and are null for ranges at most 1e-12.",
        request_directions="603 cases are 201 pairs times three planners, counted directly. ex_lower requires lower ExLCI. ex_lock also requires no loss of Lock, ex_tv no rise in target TV, ex_lock_tv both. Tolerance is 1e-12. Each by_cell count and all_cells count uses 603 cases. after_averaging applies all criteria to each case's 15-cell mean changes. count_histogram[k] counts cases meeting all criteria in exactly k cells.",
        directions="Signs within 180 setting-cell combinations. by_cell counts out of 12, by_setting and macro_cells out of 15, by_fit out of 36 and by_schedule out of 60. all_cells counts settings unanimous across all cells. after_averaging counts signs of setting means. Ties within 1e-12.")
    return dict(n=n, fits=FITS, schedules=H, models=ss.MODELS, arms=ss.ARMS, metrics=ss.METRICS,
                pairs=pairs, checked_prior=checked, interpretation=detail,
                checks=dict(request_means=D*FITS*H*M*A*Q,
                            fixed_expansion_scores=H*cases.shape[2]*Q if fixed is not None else 0),
                windows={str(n): dict(macro=macro, directions=directions(grid),
                                      request_directions=request_directions(cases),
                                      domains=domains, models=models, settings=settings)})


def display(result):
    n = result["n"]
    data = result["windows"][str(n)]
    macro = data["macro"]
    print(f"\n{FITS} fits x {H} schedules at n={n}. Cell mean (SD) for equally weighted settings.")
    print(f"{'Level or difference':30s}"+"".join(f"{m:>17s}" for m in ss.METRICS))
    for name, row in {**macro["levels"], **macro["contrasts"]}.items():
        print(f"{name:30s}"+"".join(f"{v['mean']:9.4f} ({v['sd']:.4f})" for v in row.values()))
    print("\nExLCI changes across panels. Shares of centered sums of squares are descriptive.")
    print(f"{'Difference':30s} {'Min':>8s} {'Max':>8s}   {'Fit':>6s} {'Noise':>6s} {'Rest':>6s}   Lower in cells / settings x cells")
    for name, row in macro["contrasts"].items():
        info = row["ex"]
        lower = data["directions"][name]["ex"]["lower"]
        shares = " ".join(f"{x['share']:6.1%}" if x["share"] is not None else "     -"
                          for x in info["decomposition"].values())
        print(f"{name:30s} {info['min']:8.4f} {info['max']:8.4f}   {shares}"
              f"   {lower['macro_cells']:2d}/15    {lower['total']:3d}/180")

    print("\nCases out of 603 meeting criteria in all 15 cells / after averaging over cells.")
    print(f"{'Difference':30s} {'Lower Ex':>12s} {'+ Lock':>12s} {'+ TV':>12s} {'+ Both':>12s}")
    for name, row in data["request_directions"].items():
        print(f"{name:30s}"+"".join(f"     {v['all_cells']:3d}/{v['after_averaging']:3d}"
                                   for v in row.values()))


def main():
    p = argparse.ArgumentParser(description="Crossed fit and rendering sensitivity at equal image budgets.")
    p.add_argument("--protocol", type=Path, default=HERE.parent/"code"/"protocol")
    p.add_argument("--extract", type=Path, help="directory containing panels/{domain}_crossed.npz")
    p.add_argument("--root", type=Path, help="project root with benchmark training labels")
    p.add_argument("--workers", type=int, default=4, help="number of extraction workers, capped at four")
    p.add_argument("--n", type=int, choices=(100, 250), default=250, help="prefix length per stream")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.extract and not args.root:
        p.error("--extract requires --root")
    if args.workers < 1:
        p.error("--workers must be positive")
    path = score_file(args.n)
    blob = (extract(args.extract, args.root, args.protocol, args.n, args.workers)
            if args.extract else path.read_bytes())
    result = replay(blob, args.protocol, args.n)
    if args.extract:
        ss.write(path, blob)
    ss.write(args.output, (json.dumps(result, allow_nan=False, indent=2)+"\n").encode())
    display(result)


if __name__ == "__main__":
    main()
