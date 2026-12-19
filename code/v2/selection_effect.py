"""Decompose pooled marginal error into workload and planner effects at m=10.

For each attribute the event of interest is its less common training value.
All expectations over validation requests weight unique requests equally.
No test scores, image probes, student models or fitted parameters are used.
"""
import json
import numpy as np
from core import ATTRS, DOMAIN, RS, ev_of, labels

PLANNERS = ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b', 'gpt-5.4-mini', 'claude-haiku-4-5')


def validation():
    reqs = {}
    for e in json.loads((RS / 'edges_validation.json').read_text()):
        for v in (None, 0, 1):
            ev = ev_of(e, v)
            reqs[json.dumps({str(i): ev[i] for i in sorted(ev)})] = ev
    return reqs


def frequencies(m=10):
    if DOMAIN != 'celeba':
        raise ValueError('Use V2_DOMAIN=celeba.')
    tr = labels('train')
    rare = (tr.mean(axis=0) < .5).astype(np.int64)
    base = (tr == rare).mean(axis=0)
    reqs = validation()
    def conditional(ev):
        s = list(ev)
        sel = np.all(tr[:, s] == list(ev.values()), axis=1)
        return (tr[sel] == rare).mean(axis=0)
    reference = np.mean([conditional(ev) for ev in reqs.values()], axis=0)
    if len(reqs) != 748 or m != 10:
        raise ValueError("Expected 748 requests with ten records each")
    pools = {}
    for planner in PLANNERS:
        with np.load(RS / f'llm_plans_{planner}_validation.npz') as z:
            rows = []
            for key, ev in reqs.items():
                x = z[key][:m]
                if x.shape != (m, len(ATTRS)) or not np.all(x[:, list(ev)] == list(ev.values())):
                    raise ValueError(f'Invalid completions for {planner}, request {key}')
                rows.append((x == rare).mean(axis=0))
        pools[planner] = np.mean(rows, axis=0)
    return rare, base, reference, pools


def decompose(rare, base, reference, pools):
    shift = reference - base
    out = {'requests': 748, 'per_request': 10, 'attributes': ATTRS,
           'rare_value': rare.tolist(), 'population': base.tolist(),
           'validation_reference': reference.tolist(), 'selection_shift': shift.tolist(),
           'population_mean': float(base.mean()), 'selection_mean': float(shift.mean()), 'planners': {}}
    for planner, pool in pools.items():
        error = pool - reference
        out['planners'][planner] = {
            'planner_error': error.tolist(), 'pool_minus_population': (pool - base).tolist(),
            'planner_mean': float(error.mean()), 'pooled_mean': float((pool - base).mean()),
            'planner_mae': float(np.abs(error).mean()), 'pooled_mae': float(np.abs(pool - base).mean()),
            'opposing_signs': int((error * shift < 0).sum()),
            'error_reduced': int((np.abs(pool - base) < np.abs(error)).sum()),
        }
    return out


if __name__ == '__main__':
    print(json.dumps(decompose(*frequencies()), indent=2))
