"""Compare the radius center to three aligned image generators.

python analysis/center_score.py --protocol code/protocol --output out.json
python analysis/center_score.py --protocol code/protocol --extract ../.. \
  --pooled "$RUN/pooled_images" --center "$RUN/center_images" \
  --output "$RUN/center_score.json"

Extract after crossrender.py --n 250. Verify every archived baseline score,
all branch draws and every reused plan and decoding before exporting scores.
Replay uses NumPy, paired.py, channel.py, crossrender.py, the manifests and
center_scores.json.gz. When available the three-arm archive is checked again.

The primary comparisons are the center minus each baseline at positions
[0,250), for all six crossrender endpoints. The same row-matched correction
also yields three descriptive center-to-baseline squared distances. These
are distances between decoded parent distributions, not paired score changes.
"""
import argparse
import gzip
from itertools import combinations
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import crossrender as cr
import paired
from channel import cells, histogram

FILE = Path(__file__).with_name("center_scores.json.gz")
N = 250
ARMS = ("center", *cr.ARMS)
PICKS = ("conditional", "pooled", "fresh")
KEYS = cr.KEYS
WIDTH = len(ARMS)*len(KEYS)
TOL = 1.e-12


def check_equal(x, y):
    np.testing.assert_allclose(x, y, atol=TOL, rtol=0, equal_nan=False)
    return float(np.abs(np.subtract(x, y)).max())


def center_streams(path, e, k, branches, reference):
    """Each pick of 0/1 must exactly reuse its indicated baseline at this row."""
    with np.load(path) as f:
        plans, rv, decoded, picks = (f[q] for q in ("plans", "branches", "decoded", "picks"))
    assert plans.shape == decoded.shape == (3, N, k)
    assert picks.shape == (3, N) and rv.shape == (2, N)
    assert np.isin(plans, (0, 1)).all() and np.isin(decoded, (0, 1)).all()
    assert np.isin(picks, (0, 1, 2)).all()
    np.testing.assert_array_equal(rv, branches)
    cr.check_plans(plans, rv, e)
    for j, name in enumerate(PICKS[:2]):
        copied = picks == j
        x, p = reference[name]
        np.testing.assert_array_equal(plans[copied], p[copied], err_msg=f"{path}: {name} plans")
        np.testing.assert_array_equal(decoded[copied], x[copied], err_msg=f"{path}: {name} decodings")
    counts = np.stack([(picks == j).sum(1) for j in range(len(PICKS))], axis=1)
    return decoded.astype(np.int16), counts


def pair_distances(images, triples):
    """Off-diagonal estimator on (center, baseline) pairs sharing render noise."""
    x = cells(images[0][0], triples)
    hx = histogram(x)
    scores = []
    for other in images[1:]:
        y = cells(other[0], triples)
        gap = hx-histogram(y)
        diagonal = 2*float((x != y).mean())
        scores.append((N*float((gap*gap).sum(1).mean())-diagonal)/(N-1))
    return scores


def baselines():
    return cr.unpack(cr.score_file(N).read_bytes(), N)


def extract_domain(d, root, pooled, center, protocol, prior):
    edges, _, keep, groups = paired.protocol(protocol/d)
    ids = np.flatnonzero(keep).tolist()
    assert ids == prior["ids"]
    name = "" if d == "celeba" else "_"+d
    folder = root/"repro"/("results_v2"+name)
    attrs = paired.read(protocol/d/"attrs_selected.json")
    assert paired.read(root/"repro"/("runs_v2"+name)/"attrs_selected.json") == attrs
    for split in ("test", "validation"):
        f = "edges_"+split+".json"
        assert paired.read(folder/f) == paired.read(protocol/d/f)
    train = paired.train(root, d, attrs)
    out = dict(ids=ids, groups=groups[keep].tolist(), scores=[], picks=[],
               checked_values=0, max_baseline_error=0.)
    for pos, i in enumerate(ids):
        e = edges[i]
        fields = list(map(int, e["coarse"]))
        triples = np.array(list(combinations(sorted(set(range(len(attrs)))-set(fields)), 3)))
        matched = train[(train[:, fields] == list(e["coarse"].values())).all(axis=1)]
        assert len(matched) == e["support"]
        assert abs(matched[:, e["refinement_factor"]].mean()-e["q_r1"]) < TOL
        target = sum(len(x)*histogram(cells(x, triples)) for x in
                     np.array_split(matched, 1+len(matched)//2048))/len(matched)
        # CelebA's second mixture stream starts after 500 draws, even at n=250.
        rng = np.random.default_rng([i, 99])
        width = 500 if d == "celeba" else 250
        branches = (rng.random((2, width)) < e["q_r1"])[:, :N]
        row, picks = [], []
        for j, model in enumerate(paired.LLMS):
            reference = {}
            for arm in cr.ARMS:
                x, rv, plans = cr.arm_data(folder, pooled/d, model, e, arm, d == "celeba",
                                           N, with_plans=True)
                np.testing.assert_array_equal(rv, branches)
                assert x.shape == (3, N, len(attrs))
                reference[arm] = (x, plans)
            path = center/d/model/f"edge{i:03d}.npz"
            new, counts = center_streams(path, e, len(attrs), branches, reference)
            images = [new] + [reference[arm][0] for arm in cr.ARMS]
            scores = np.array(cr.compare(images, target, triples, e, N))
            err = check_equal(scores[1:], prior["scores"][pos][j])
            out["max_baseline_error"] = max(out["max_baseline_error"], err)
            out["checked_values"] += scores[1:].size
            distances = pair_distances(images, triples)
            check_equal(distances[cr.ARMS.index("expansion")], scores[0, KEYS.index("teacher")])
            row.append(scores.ravel().tolist()+distances)
            picks.append(counts.tolist())
        out["scores"].append(row)
        out["picks"].append(picks)
    print(d, len(ids), "requests, verified", out["checked_values"], "baseline scores", flush=True)
    return out


def extract(args):
    base = baselines()
    scores = {d: extract_domain(d, args.extract, args.pooled, args.center, args.protocol, base[d])
              for d in paired.DOMAINS}
    payload = dict(n=N, arms=ARMS, scores=KEYS, distances=cr.ARMS,
                   picks=PICKS, streams=cr.S, domains=scores)
    return gzip.compress(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(), mtime=0)


def report(flat, resamples, families=(18, 54)):
    mean = flat[:WIDTH].reshape(len(ARMS), len(KEYS))
    draws = resamples[:, :WIDTH].reshape(len(resamples), len(ARMS), len(KEYS))
    result = {arm: dict(zip(KEYS, row.tolist())) for arm, row in zip(ARMS, mean)}
    result["levels"] = {
        arm: {key: paired.ci(value, v) for key, value, v in zip(KEYS, mean[j], draws[:, j].T)}
        for j, arm in enumerate(ARMS)}
    for j, arm in enumerate(ARMS[1:], 1):
        name = "center_minus_"+arm
        delta, z = mean[0]-mean[j], draws[:, 0]-draws[:, j]
        for family in (1, *families):
            destination = result if family == 1 else result.setdefault(f"bonf{family}", {})
            destination[name] = {key: paired.ci(value, v, .05/family)
                                 for key, value, v in zip(KEYS, delta, z.T)}
    result["center_squared_to"] = {
        arm: paired.ci(value, v) for arm, value, v in
        zip(cr.ARMS, flat[WIDTH:], resamples[:, WIDTH:].T)}
    return result


def reuse(counts):
    totals = counts.sum(axis=0)
    return dict(total=int(totals.sum()), reused=int(totals[:2].sum()),
                by_source=dict(zip(PICKS, totals.tolist())),
                streams={s: dict(zip(PICKS, v.tolist())) for s, v in zip(cr.S, counts)})


def replay(blob, protocol):
    payload = json.loads(gzip.decompress(blob))
    assert payload["n"] == N and tuple(payload["arms"]) == ARMS
    assert tuple(payload["distances"]) == cr.ARMS and tuple(payload["scores"]) == KEYS
    assert tuple(payload["picks"]) == PICKS and tuple(payload["streams"]) == cr.S
    prior = baselines() if cr.score_file(N).is_file() else None
    rng = np.random.default_rng(cr.SEED)
    out = dict(n=N, arms=ARMS, metrics=KEYS, replicates=paired.B, seed=cr.SEED,
               domains={}, settings={}, reuse={}, checked_values=0, max_baseline_error=0.)
    rows, means, counts = [], [], np.zeros((3, 3), dtype=np.int64)
    for d in paired.DOMAINS:
        _, _, keep, groups = paired.protocol(protocol/d)
        ids = np.flatnonzero(keep)
        tab = payload["domains"][d]
        assert ids.tolist() == tab["ids"] and groups[keep].tolist() == tab["groups"]
        x = np.asarray(tab["scores"])
        assert x.shape == (len(ids), len(paired.LLMS), WIDTH+len(cr.ARMS)) and np.isfinite(x).all()
        scores = x[:, :, :WIDTH].reshape(len(ids), len(paired.LLMS), len(ARMS), len(KEYS))
        assert tab["checked_values"] == scores[:, :, 1:].size
        assert 0. <= tab["max_baseline_error"] <= TOL
        out["checked_values"] += tab["checked_values"]
        out["max_baseline_error"] = max(out["max_baseline_error"], tab["max_baseline_error"])
        if prior is not None:
            assert prior[d]["ids"] == tab["ids"]
            check_equal(scores[:, :, 1:], prior[d]["scores"])
        check_equal(scores[:, :, -1, 0], 0.)
        check_equal(scores[:, :, 0, 0], x[:, :, -1])
        lock = scores[..., KEYS.index("lock")]
        assert np.all((lock >= 0) & (lock <= 1))
        check_equal(lock*N, (lock*N).round())
        p = np.array(tab["picks"])
        assert p.shape == (len(ids), len(paired.LLMS), 3, 3) and p.dtype.kind in "iu"
        assert np.all(p >= 0) and np.all(p.sum(-1) == N)
        counts += p.sum((0, 1))
        out["reuse"][d] = {m: reuse(p[:, j].sum(0)) for j, m in enumerate(paired.LLMS)}
        labels, inv = np.unique(groups[keep], return_inverse=True)
        size = len(labels)
        weights = rng.multinomial(size, np.full(size, 1/size), size=paired.B)[:, inv]
        weights = weights/weights.sum(1, keepdims=True)
        out["settings"][d] = {
            model: report(x[:, j].mean(0), weights @ x[:, j], (12,))
            for j, model in enumerate(paired.LLMS)}
        avg = x.mean(1)
        rows.append((ids, groups[keep], avg))
        means.append(avg.mean(0))
        out["domains"][d] = report(means[-1], weights @ avg, (4,))
    out["reuse_total"] = reuse(counts)
    assert out["reuse_total"]["total"] == 603*3*N
    assert out["checked_values"] == 603*len(cr.ARMS)*len(KEYS)
    out["synced_all_domains"] = cr.synchronized(rows, np.mean(means, 0), summarize=report)
    out["interpretation"] = dict(
        comparisons="Center minus each comparator. Point estimate, lower and upper 95% limits.",
        teacher="Paired squared distance of decoded parent triples to expansion",
        target="Corrected squared distance of decoded parent triples to the empirical labels",
        ex="Target ExLCI", lock="All requested coarse bits recovered",
        s2="Squared discrepancy between coarse and target-weighted mixtures",
        fid="Triple TV of coarse decodings to the empirical target",
        center_squared_to="Descriptive paired squared distance to each comparator, pointwise intervals",
        bonf4="One score and one contrast across four domains",
        bonf12="One score and one contrast across twelve settings",
        bonf18="Three new center contrasts across six metrics at the four-domain average",
        bonf54="New contrasts at a 54-test denominator allowing for 36 earlier comparisons. Joint coverage requires the same denominator on those earlier tests.",
        reuse="Numbers of reused or fresh rows. These counts do not estimate mixture weights.",
        resampling="Teachers and arms stay together. The equal-domain aggregate also links shared edge IDs.")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=FILE.parents[1]/"code/protocol")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--extract", type=Path)
    p.add_argument("--pooled", type=Path)
    p.add_argument("--center", type=Path)
    args = p.parse_args()
    if args.extract and not (args.pooled and args.center):
        p.error("--extract requires --pooled and --center")
    data = extract(args) if args.extract else FILE.read_bytes()
    results = replay(data, args.protocol)
    if args.extract:
        cr.write(FILE, data)
    cr.write(args.output, (json.dumps(results, indent=2, allow_nan=False)+"\n").encode())
