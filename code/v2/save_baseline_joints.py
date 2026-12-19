"""Save the full-pool baseline and, when supplied, the empty-request control.

The pooled arm uses the validation records from distill.py in exactly the same
request order. An empty mask removes the marginal log-likelihood subtraction.
The separate unconditional control uses 7,480 accepted empty-request draws.
"""
import argparse
import json

import numpy as np

from core import DOMAIN, RS, RUNS
from distill import val_requests
from joints import distill_mixture
from layout import PROTOCOL

EMPTY_BUDGET = 7480


def fit(source):
    capacity = json.loads((PROTOCOL / DOMAIN / 'capacity.json').read_text())['selected_C']
    pooled = RUNS / f'mixture_{source}-pooled_distilled.npz'
    if not pooled.exists():
        with np.load(RS / f'llm_plans_{source}_validation.npz') as z:
            groups = [({}, z[key].astype(np.int64)) for key in val_requests()]
        distill_mixture(groups, C=capacity, seed=0)[0].save(pooled)
        print('saved', pooled.name, flush=True)

    unconditional = RUNS / f'mixture_{source}-uncond_distilled.npz'
    if unconditional.exists():
        return
    pool = RS / f'llm_plans_{source}_uncond.npz'
    if not pool.is_file():
        print(f'{source}: skipped optional empty-request control (no pool)', flush=True)
        return
    with np.load(pool) as z:
        records = z['{}'][:EMPTY_BUDGET].astype(np.int64)
    if len(records) < EMPTY_BUDGET:
        print(f'{source}: skipped optional empty-request control '
              f'({len(records)} of {EMPTY_BUDGET} records)', flush=True)
        return
    distill_mixture([({}, records)], C=capacity, seed=0)[0].save(unconditional)
    print('saved', unconditional.name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='+', help='planner IDs, e.g. llama3.1-8b')
    for source in parser.parse_args().sources:
        fit(source)
