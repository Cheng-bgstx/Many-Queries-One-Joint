"""Matched image comparisons. Only NumPy and Python's standard library are needed.

python paired.py                       # use the released per-edge scores
python paired.py --extract /path/to/project   # rebuild scores from all decoded streams
python paired.py --protocol /path/to/code/protocol    # check split flags against the published manifests

The extraction root contains data/ and repro/{results_v2*,runs_v2*} as in a full run.
All paths for the outputs resolve relative to this file.
"""
import argparse
import csv
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
DOMAINS = ("celeba", "cub", "sun", "awa2")
LLMS = ("qwen2.5-3b", "llama3.1-8b", "qwen3-8b")
SD = "sdxl-turbo"
AUX = ("qwen2.5-3b_upsample", "llama3.1-8b_upsample", "qwen3-14b",
       "llama3.1-8b_freetext", "gpt-5.4-mini", "claude-haiku-4-5")
METRICS = ("ex", "raw", "null", "ex_omit_r", "l2sq", "lock", "fid")
FILE = HERE / "edge_scores.csv.gz"
B = 100000


def read(path):
    return json.loads(path.read_text())


def requests(e):
    parent = {int(k): int(v) for k, v in e["coarse"].items()}
    r = int(e["refinement_factor"])
    assert r not in parent
    return {tuple(sorted(a.items())) for a in (parent, parent | {r: 0}, parent | {r: 1})}


def protocol(folder):
    """Mark any overlap across splits and join edges sharing any request within test."""
    val = set().union(*(requests(e) for e in read(folder / "edges_validation.json")))
    edges = sorted(read(folder / "edges_test.json"), key=lambda e: e["id"])
    assert [e["id"] for e in edges] == list(range(64))
    test = [requests(e) for e in edges]
    component = np.arange(len(test))
    for i, keys in enumerate(test):
        for j in range(i):
            if keys & test[j]:
                component[component == component[i]] = component[j]
    strict = np.array([not bool(keys & val) for keys in test])
    print(folder.name, "validation requests", len(val), "test requests", len(set.union(*test)),
          "common", len(set.union(*test) & val), "disjoint pairs", strict.sum(), flush=True)
    return edges, val, strict, component


def train(root, domain, attrs):
    base = root / "data" / domain
    if domain == "celeba":
        base = root / "data" / "celeba64"
        names = read(base / "attrs40_names.json")
        cols = [names.index(n) for n in attrs]
        with np.load(base / "splits.npz") as splits:
            idx = splits["train"]
        t = np.load(base / "attrs40.npy")[idx][:, cols]
    else:
        if domain == "cub":
            cols = [20, 254, 259, 260, 249, 253, 7, 6, 238, 131, 304, 209, 310, 111]
            assert attrs == ["wing_black", "primary_yellow", "primary_black", "primary_white",
                             "primary_brown", "primary_grey", "bill_cone", "bill_allpurpose",
                             "back_striped", "throat_black", "crown_black", "belly_white",
                             "wing_striped", "breast_yellow"]
        else:
            spec = read(base / "spec.json")
            cols = [spec[n][0] for n in attrs]
        t = np.load(base / "labels.npy")[np.load(base / "split.npy") == 1][:, cols]
    assert np.isin(t, [0, 1]).all()
    return t.astype(np.int8)


def hist(x, triples):
    """Compute all 8-cell histograms in one weighted-index bincount."""
    a, b, c = triples.T
    keys = x[:, a] * 4 + x[:, b] * 2 + x[:, c]
    count = np.bincount((keys + 8 * np.arange(len(triples))).ravel(), minlength=8 * len(triples))
    return count.reshape(-1, 8) / len(x)


def metrics(x, triples, omitted, reference, cols, values):
    n = len(x[0])
    c, m, t = [hist(a, triples) for a in x]
    raw = np.abs(c - m).sum(axis=1) * .5
    null = np.abs(m - t).sum(axis=1) * .5
    # Squared Euclidean distance with the multinomial self-collision terms removed.
    l2sq = ((n * (c*c).sum(axis=1) - 1) / (n - 1) +
            (m*t - c*(m+t)).sum(axis=1)).mean()
    return ((raw-null).mean(), raw.mean(), null.mean(), (raw-null)[omitted].mean(),
            l2sq, (x[0][:, cols] == values).all(axis=1).mean(),
            np.abs(c-reference).sum(axis=1).mean() * .5)


def conditions(domain):
    base = ["direct", "oracle", "pcd_data"]
    for model in LLMS:
        base.extend([model + "_expand", model + "_dist"])
    if domain != "celeba":
        yield SD, 250, base + ["llama3.1-8b_upsample_expand", "llama3.1-8b_upsample_dist"]
        return
    yield SD, 500, base + [m+"-pooled_dist" for m in LLMS] + [
        "anyorder_pq", "anyorder_dist", "oracle-pooled_dist", "oracle-ours_dist"]
    yield SD, 250, ["direct", "oracle", "llama3.1-8b_freetext_raw"] + [
        m+s for m in AUX[:4] for s in ("_dist", "_expand")]
    yield SD, 100, ["direct", "oracle"] + [m+s for m in AUX[4:] for s in ("_dist", "_expand")]
    for mode in ("vlm", "flux1-schnell"):
        yield mode, 100, ["direct", "oracle", "pcd_data", "llama3.1-8b_expand", "llama3.1-8b_dist"]


def extract(root):
    yield ["domain", "mode", "arm", "n", "edge", "disjoint", "component", *METRICS]
    for d in DOMAINS:
        suffix = "" if d == "celeba" else "_" + d
        folder = root / "repro" / ("results_v2" + suffix)
        attrs = read(root / "repro" / ("runs_v2" + suffix) / "attrs_selected.json")
        training = train(root, d, attrs)
        edges, val, strict, component = protocol(folder)
        for arm in LLMS + (AUX if d == "celeba" else ("llama3.1-8b_upsample",)):
            with np.load(folder / f"llm_plans_{arm}_validation.npz") as z:
                actual = {tuple(sorted((int(k), int(v)) for k,v in json.loads(s).items())) for s in z.files}
                assert actual == val, (d, arm)
        for i, edge in enumerate(edges):
            cols = [int(k) for k in edge["coarse"]]
            values = list(edge["coarse"].values())
            r = edge["refinement_factor"]
            rows = training[(training[:, cols] == values).all(axis=1)]
            assert len(rows) == edge["support"] and abs(rows[:, r].mean()-edge["q_r1"]) < 1e-12
            triples = np.array(list(combinations(sorted(set(range(len(attrs))) - set(cols)), 3)))
            omitted = (triples != r).all(axis=1)
            # Avoid materializing a 100k by 455 matrix for large training subsets.
            ref = sum(hist(a, triples) * len(a) for a in np.array_split(rows, (len(rows)+4095)//4096)) / len(rows)
            for mode, n, arms in conditions(d):
                if mode != SD and i >= 32:
                    continue
                for arm in arms:
                    with np.load(folder / f"img_{mode}_{arm}" / f"edge{i:03d}.npz") as z:
                        x = [z[f"dec_{s}"][:n] for s in ("coarse", "mix1", "mix2")]
                    assert all(a.shape == (n, len(attrs)) for a in x) and np.isin(x, [0,1]).all()
                    yield [d, mode, arm, n, i, int(strict[i]), component[i],
                           *metrics(x, triples, omitted, ref, cols, values)]


def load(path, manifest=None):
    out = {}
    checks = {d: protocol(manifest / d)[2:] for d in DOMAINS} if manifest else {}
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            d, mode, a, n, i = r["domain"], r["mode"], r["arm"], int(r["n"]), int(r["edge"])
            s, c = int(r["disjoint"]), int(r["component"])
            if checks:
                assert checks[d][0][i] == s and checks[d][1][i] == c
            out.setdefault((d, mode, n, a), []).append([i, s, c, *[float(r[k]) for k in METRICS]])
    assert set(out) == {(d, mode, n, a) for d in DOMAINS for mode, n, arms in conditions(d) for a in arms}
    for key, rows in out.items():
        rows = np.asarray(sorted(rows))
        assert np.all(rows[:, 0] == np.arange(64 if key[1] == SD else 32))
        assert np.isfinite(rows).all() and np.allclose(rows[:,3], rows[:,4] - rows[:,5])
        out[key] = rows
    return out


def weights(components):
    """Resample connected components jointly across arms. Give edges equal weight within each replicate."""
    groups, inv = np.unique(components, return_inverse=True)
    k = len(groups)
    rng = np.random.default_rng(20261212)
    count = rng.multinomial(k, np.full(k, 1/k), size=B)[:, inv]
    return count / count.sum(1, keepdims=True)


def ci(x, replicates, alpha=.05):
    return [float(x), *np.quantile(replicates, [alpha/2, 1-alpha/2]).tolist()]


def compare(scores, split):
    rows = scores["oracle"]
    assert all(np.array_equal(x[:, :3], rows[:, :3]) for x in scores.values())
    keep = rows[:, 1] == 1 if split == "disjoint" else np.ones(len(rows), bool)
    x = {a: v[keep, 3:] for a, v in scores.items()}
    w = weights(rows[keep, 2])
    means = {a: v.mean(0) for a, v in x.items()}
    boot = {a: w @ v for a, v in x.items()}
    scale = means["direct"][0] - means["oracle"][0]
    boot_scale = boot["direct"][:, 0] - boot["oracle"][:, 0]
    result = {"pairs": int(keep.sum()), "groups": int(len(set(rows[keep, 2]))),
              "edge_ids": rows[keep, 0].astype(int).tolist()}
    for a in x:
        result[a] = {k: ci(means[a][j], boot[a][:, j]) for j, k in enumerate(METRICS)}
        result[a]["closure"] = ci((means["direct"][0]-means[a][0])/scale,
                                  (boot["direct"][:,0]-boot[a][:,0])/boot_scale)
    contrasts = []
    for b in x:
        if b.endswith(("_expand", "_raw")):
            contrasts.append((b.rsplit("_",1)[0]+"_dist", b))
        if b.endswith("-pooled_dist"):
            a = b.removesuffix("-pooled_dist") + ("-ours_dist" if b.startswith("oracle") else "_dist")
            contrasts.append((a, b))
    for a, b in contrasts:
        delta, draws = means[a] - means[b], boot[a] - boot[b]
        rec = {k: ci(delta[j], draws[:,j]) for j,k in enumerate(METRICS)}
        rec["closure"] = ci(-delta[0]/scale, -draws[:,0]/boot_scale)
        rec["ex_bonf12"] = ci(delta[0], draws[:,0], .05/12)
        rec["wins"] = int((x[a][:,0] < x[b][:,0]).sum())
        result[a + " - " + b] = rec
    return result


def shard_check(scores, edges):
    """Link matching request positions in the two original Qwen3 test shards."""
    a, b = scores["qwen3-8b_dist"], scores["qwen3-8b_expand"]
    groups = a[:, 2].astype(int)
    # llm_plan.py deduplicates requests in insertion order before assigning
    # alternating keys to shards. Link on the full schedule before filtering.
    order = {}
    for i, e in enumerate(edges):
        assert e["id"] == i
        parent = {int(k): v for k, v in e["coarse"].items()}
        r = e["refinement_factor"]
        for req in (parent, parent | {r: 0}, parent | {r: 1}):
            order.setdefault(tuple(sorted(req.items())), i)
    ids = list(order.values())
    for i, j in zip(ids[::2], ids[1::2]):
        groups[groups == groups[j]] = groups[i]
    keep = a[:, 1] == 1
    delta = a[keep, 3] - b[keep, 3]
    draws = weights(groups[keep]) @ delta
    return {"groups": len(set(groups[keep])), "ex_bonf12": ci(delta.mean(), draws, .05/12)}


def summarize(data, manifest=None):
    manifest = manifest or HERE.parent / "code" / "protocol"
    result = {}
    for d in DOMAINS:
        for mode, n, arms in conditions(d):
            scores = {a: data[d,mode,n,a] for a in arms}
            r = {s: compare(scores, s) for s in ("full", "disjoint")}
            if d in ("celeba", "awa2") and "qwen3-8b_expand" in scores:
                edges = read(manifest / d / "edges_test.json")
                contrast = r["disjoint"]["qwen3-8b_dist - qwen3-8b_expand"]
                contrast["shard_check"] = shard_check(scores, edges)
            result.setdefault(d, {}).setdefault(mode, {})[str(n)] = r
            print(d, mode, n, r["disjoint"]["pairs"], "disjoint pairs", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "image_stats.json")
    args = parser.parse_args()
    if args.extract:
        rows = list(extract(args.extract))
        with gzip.open(FILE, "wt") as stream:
            csv.writer(stream).writerows(rows)
    stats = summarize(load(FILE, args.protocol), args.protocol)
    args.output.write_text(json.dumps(stats, indent=1, allow_nan=False) + "\n")
