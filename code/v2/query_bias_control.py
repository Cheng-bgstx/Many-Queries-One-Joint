"""Query weighting controls at m=10 per validation request (7480 samples, C=256, seed 0).

For a compatible teacher, its joint is one maximizer of the unrestricted
population conditional likelihood. Other maximizers can exist. Pooled likelihood
targets the request-weighted mixture, which can have different marginals.
  1. oracle   : exact empirical q* teacher on the standard validation set S (which favours rare values)
                + saves mixture_oracle-ours_distilled.npz and mixture_oracle-pooled_distilled.npz for SDXL images
  2. anyorder : data-trained any-order net teacher on S
  3. llama3.1-8b_skew : Llama-3.1-8B validation pool under a skewed query workload (Male=1 requests weighted 5x)

-> results_v2/query_bias_control.json
"""
import json
import sys
import numpy as np
import torch

from core import ATTRS, RS, RUNS, Empirical, ev_of, labels, proj_hist, triples  # noqa: E402
from distill_extra import EDGES, evaluate, pools  # noqa: E402
from joints import AnyOrderNet, AnyOrderSampler, distill_mixture  # noqa: E402
from same_info_baselines import teacher_fit  # noqa: E402

K = len(ATTRS)


def val_requests():
    reqs = {}
    for e in json.load(open(RS / 'edges_validation.json')):
        for v in (None, 0, 1):
            ev = ev_of(e, v)
            reqs[json.dumps({str(k): ev[k] for k in sorted(ev)})] = ev
    return reqs


def marginal_err(q, q_star_m):
    m = q({}, 20000, np.random.default_rng(0)).mean(0)
    return float(np.abs(m - q_star_m).mean())


def sampler_teacher_fit(q, teacher_fn, n=500):
    tv = []
    for e in EDGES:
        ev = ev_of(e)
        cols = triples(e, K)
        t = teacher_fn(ev, n, np.random.default_rng([e['id'], 17]))
        s = q(ev, 2000, np.random.default_rng([e['id'], 13]))
        tv.append((0.5 * np.abs(proj_hist(s, cols) - proj_hist(t, cols)).sum(1)).mean())
    return float(np.mean(tv))


def main():
    reqs = val_requests()
    tr = labels('train')
    q_star_m = tr.mean(0)
    emp = Empirical(tr)
    out = {}

    # 1. Oracle teacher at matched budget m=10 (7480 samples)
    oracle_P = [(ev, emp(ev, 10, np.random.default_rng([i, 7]))) for i, ev in enumerate(reqs.values())]
    oracle_U = [({}, emp({}, 7480, np.random.default_rng(77)))]
    for tag, grp in (('uncond', oracle_U), ('ours', oracle_P), ('pooled', [({}, s) for _, s in oracle_P])):
        q, _ = distill_mixture(grp, C=256)
        if tag in ('ours', 'pooled'):
            q.save(RUNS / f'mixture_oracle-{tag}_distilled.npz')
        r = evaluate(q)
        r['teacher_tv3'] = r['fidelity_tv3']  # teacher IS q*
        r['marginal_mae'] = marginal_err(q, q_star_m)
        out[f'oracle|{tag}|m10'] = r
        print(f'oracle|{tag}|m10', {k: round(v, 4) for k, v in r.items()}, flush=True)

    # 2. AnyOrderNet teacher at matched budget m=10 (7480 samples)
    net = AnyOrderNet(K)
    net.load_state_dict(torch.load(RUNS / 'anyorder_w512.pt', map_location='cuda', weights_only=True))
    ao = AnyOrderSampler(net.cuda().eval())
    ao_P = [(ev, ao(ev, 10, np.random.default_rng([i, 11]))) for i, ev in enumerate(reqs.values())]
    ao_U = [({}, ao({}, 7480, np.random.default_rng(88)))]
    for tag, grp in (('uncond', ao_U), ('ours', ao_P), ('pooled', [({}, s) for _, s in ao_P])):
        q, _ = distill_mixture(grp, C=256)
        r = evaluate(q)
        r['teacher_tv3'] = sampler_teacher_fit(q, ao)
        r['marginal_mae'] = marginal_err(q, q_star_m)
        out[f'anyorder|{tag}|m10'] = r
        print(f'anyorder|{tag}|m10', {k: round(v, 4) for k, v in r.items()}, flush=True)

    # 3. Skewed query workload on Llama-3.1-8B (Male=1 requests weighted 5x vs others 1x, m=10)
    male_idx = ATTRS.index('Male')
    llama_P = [(ev, s[:10]) for ev, s in pools('llama3.1-8b')]
    gw = [5.0 if ev.get(male_idx) == 1 else 1.0 for ev, _ in llama_P]
    for tag, grp in (('ours', llama_P), ('pooled', [({}, s) for _, s in llama_P])):
        q, _ = distill_mixture(grp, C=256, group_w=gw)
        r = evaluate(q)
        r['teacher_tv3'] = teacher_fit(q, 'llama3.1-8b')
        r['marginal_mae'] = marginal_err(q, q_star_m)
        out[f'llama3.1-8b_skew|{tag}|m10'] = r
        print(f'llama3.1-8b_skew|{tag}|m10', {k: round(v, 4) for k, v in r.items()}, flush=True)

    (RS / 'query_bias_control.json').write_text(json.dumps(out, indent=1))
    print('Saved results_v2/query_bias_control.json', flush=True)


if __name__ == '__main__':
    main()
