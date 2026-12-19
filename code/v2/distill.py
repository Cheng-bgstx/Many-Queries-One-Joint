"""Sample-based projective distillation onto one tractable joint, using VALIDATION requests only (request overlap documented in protocol.py).

  anyorder : 500 per-query samples of the data-trained any-order net for every validation request (matched information)
  {llm}    : the deployed planner's free-sampled pool for every validation request (llm_plan.py ... validation)
-> runs_v2/mixture_{source}_distilled.npz, runs_v2/mixture_{source}_distilled.json
Usage: python distill.py SOURCE
"""
import json
import argparse
from layout import PROTOCOL
from core import DOMAIN
import numpy as np
import torch

from core import ATTRS, RS, RUNS, Empirical, ev_of, labels  # noqa: E402
from joints import AnyOrderNet, AnyOrderSampler, distill_mixture  # noqa: E402


def val_requests():
    reqs = {}
    for e in json.load(open(RS/'edges_validation.json')):
        for v in (None, 0, 1):
            ev = ev_of(e, v)
            reqs[json.dumps({str(k): ev[k] for k in sorted(ev)})] = ev
    return reqs


def main(source, n=500, device="cuda", steps=4000, batch=16384):
    reqs = val_requests()
    if source == 'oracle':  # control: samples of the (compatible) empirical conditionals
        f = Empirical(labels('train'))
        samples = [(ev, f(ev, n, np.random.default_rng([i, 5]))) for i, ev in enumerate(reqs.values())]
    elif source == 'anyorder':
        m = AnyOrderNet(len(ATTRS)); m.load_state_dict(torch.load(RUNS/'anyorder_w512.pt', map_location=device))
        f = AnyOrderSampler(m.to(device).eval(), dev=device)
        samples = [(ev, f(ev, n, np.random.default_rng([i, 5]))) for i, ev in enumerate(reqs.values())]
    else:
        z = np.load(RS/f'llm_plans_{source}_validation.npz')
        samples = [(ev, z[k].astype(np.int64)) for k, ev in reqs.items()]
    # Use the recorded model selection for all replications.
    C = json.loads((PROTOCOL / DOMAIN / 'capacity.json').read_text())['selected_C']
    mj, loss = distill_mixture(samples, C=C, dev=device, steps=steps, batch=batch)
    mj.save(RUNS/f'mixture_{source}_distilled.npz')
    (RUNS/f'mixture_{source}_distilled.json').write_text(json.dumps(
        {'source': source, 'requests': len(samples), 'samples': int(sum(len(s) for _, s in samples)), 'C': C,
         'final_conditional_nll': loss, 'steps': steps, 'device': device, 'batch': batch}, indent=1))
    print(source, len(samples), loss, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    parser.add_argument('--steps', default=4000, type=int)
    parser.add_argument('--batch', default=16384, type=int)
    main(**vars(parser.parse_args()))
