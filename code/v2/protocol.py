"""Inspect or install the exact request manifests used for the benchmark."""
import argparse
import json
from layout import PROTOCOL, ROOT

DOMAINS = ("celeba", "cub", "sun", "awa2")


def requests(edge, k):
    coarse = {int(i): v for i, v in edge["coarse"].items()}
    r = edge["refinement_factor"]
    if not (1 <= len(coarse) <= 4 and 0 <= r < k and r not in coarse
            and all(0 <= i < k and v in (0, 1) for i, v in coarse.items())
            and 0 < edge["q_r1"] < 1):
        raise ValueError(f"Invalid edge {edge}")
    return [tuple(sorted(ev.items())) for ev in (coarse, {**coarse, r: 0}, {**coarse, r: 1})]


def check(domain):
    d = PROTOCOL / domain
    attrs = json.loads((d / "attrs_selected.json").read_text())
    splits = {}
    for split, count in (("validation", 256), ("test", 64)):
        edges = json.loads((d / f"edges_{split}.json").read_text())
        if [e["id"] for e in edges] != list(range(count)):
            raise ValueError(f"Invalid edge IDs for {domain}/{split}")
        splits[split] = [requests(e, len(attrs)) for e in edges]
    fit = set().union(*splits["validation"])
    test = set().union(*splits["test"])
    clean = [i for i, t in enumerate(splits["test"]) if fit.isdisjoint(t)]
    return dict(domain=domain, attributes=len(attrs), validation=len(fit), test=len(test),
                overlap=len(fit & test), unseen_coarse=sum(t[0] not in fit for t in splits["test"]),
                disjoint_pairs=len(clean), disjoint_ids=clean)


def install(domain):
    d = PROTOCOL / domain
    suffix = "" if domain == "celeba" else "_" + domain
    rs = ROOT / "repro" / ("results_v2" + suffix)
    runs = ROOT / "repro" / ("runs_v2" + suffix)
    files = {"edges_validation.json": rs, "edges_test.json": rs, "attrs_selected.json": runs}
    if (d / "spec.json").exists():
        files["spec.json"] = ROOT / "data" / domain
    for file, folder in files.items():
        dst = folder / file
        dst.parent.mkdir(parents=True, exist_ok=True)
        expected = (d / file).read_text()
        if dst.exists():
            if json.loads(dst.read_text()) != json.loads(expected):
                raise ValueError(f"Different protocol already exists at {dst}. Choose another MQJ_ROOT.")
        else:
            dst.write_text(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="copy immutable manifests to the run directory")
    parser.add_argument("--domain", choices=DOMAINS, help="process one domain only")
    args = parser.parse_args()
    for domain in [args.domain] if args.domain else DOMAINS:
        print(json.dumps(check(domain)))
        if args.install:
            install(domain)
