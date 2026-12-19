"""B5 + B6 (plan level, TEST edges, reuse the validation pools; no new sampling).

  mixing  : add k real population records (uniform draws from the train split) to the planner's samples.
            Objective = (1-a) * projective conditional objective on the planner's samples + a * log-likelihood of the real
            records, a = k / (k + #planner samples) (every record, generated or real, weighs the same).
            k in {0, 100, 1000, 10000}; plus the real records alone (plain maximum likelihood) for the same k.
  capacity: number of mixture components C in {16, 64, 256, 1024} for every planner and for the real data (Oracle-PCD fit).
-> results_v2/distill_data_capacity.json
"""
import json
import sys
import numpy as np

from core import labels  # noqa: E402
from distill_extra import evaluate, pools  # noqa: E402
from joints import distill_mixture  # noqa: E402
from core import RS  # noqa: E402

LLMS = ['qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b']


def main(parts):
    path = RS/'distill_data_capacity.json'
    out = json.load(open(path)) if path.exists() else {}
    save = lambda: path.write_text(json.dumps(out, indent=1))
    tr = labels('train')
    real = tr[np.random.default_rng(0).permutation(len(tr))]
    out['n_train'] = len(tr)
    if 'mixing' in parts:
        for k in (100, 1000, 10000):
            key = f'real_only|{k}'
            if key not in out:
                out[key] = evaluate(distill_mixture([({}, real[:k])], C=256)[0]); print(key, out[key], flush=True); save()
        for src in LLMS:
            P = pools(src)
            M = sum(len(s) for _, s in P)
            for k in (0, 100, 1000, 10000):
                key = f'mixing|{src}|{k}'
                if key in out:
                    continue
                a = k/(k+M)
                groups = P + ([({}, real[:k])] if k else [])
                gw = [(1-a)/len(P)]*len(P) + ([a] if k else [])
                out[key] = evaluate(distill_mixture(groups, C=256, group_w=gw)[0]); out[key]['alpha'] = a
                print(key, out[key], flush=True); save()
    if 'balanced' in parts:  # the same k real records, but weighted a = 1/2 against the planner's samples
        for src in LLMS:
            P = pools(src)
            for k in (100, 1000, 10000):
                key = f'balanced|{src}|{k}'
                if key not in out:
                    gw = [.5/len(P)]*len(P) + [.5]
                    out[key] = evaluate(distill_mixture(P + [({}, real[:k])], C=256, group_w=gw)[0])
                    print(key, out[key], flush=True); save()
    if 'capacity' in parts:
        for C in (16, 64, 256, 1024):
            key = f'capacity|real|{C}'
            if key not in out:
                out[key] = evaluate(distill_mixture([({}, tr)], C=C)[0]); print(key, out[key], flush=True); save()
            for src in LLMS:
                key = f'capacity|{src}|{C}'
                if key not in out:
                    out[key] = evaluate(distill_mixture(pools(src), C=C)[0]); print(key, out[key], flush=True); save()


if __name__ == '__main__':
    main(sys.argv[1:] or ['mixing', 'capacity'])
