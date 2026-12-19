"""Controlled calibration of the ExLCI3 estimator at the 16-attribute protocol (no images, no LLMs).

Families with a known answer, built from the data-trained mixture (runs_v2/mixture_data.npz) on the 64 test pairs:
  compatible   : coarse and refined requests both condition q_tau (true LCI3 = 0)
  incompatible : coarse request conditions q_tau, refined requests condition a perturbed joint q'_tau (logits + N(0, s^2),
                 s in {0.5, 1}); mixture weights q_tau(r | a_S); true LCI3 computed exactly from the mixtures
tau scales all component logits (tau = 0.5 flatter, 1 as fitted, 3 near-deterministic, like the API planners).
For n in {100, 250, 500, 2000} per stream and 10 repetitions per pair: mean of raw LCI3 and ExLCI3 against the truth,
their s.d. over repetitions, and the share of compatible pairs whose ExLCI3 exceeds .01.
-> results_v2/estimator_calibration.json
"""
import itertools
import json
import sys
import numpy as np

from core import ATTRS, RS, RUNS, MixtureJoint, ev_of, exlci3, proj_hist, triples  # noqa: E402

K = len(ATTRS)
CELLS = np.array(list(itertools.product((0, 1), repeat=3)))[:, ::-1]  # cell index = x0 + 2 x1 + 4 x2 (proj_hist order)


def exact_proj(q, ev, cols):
    post = np.exp(q.log_post(ev)); t = 1/(1+np.exp(-q.logit_t))  # [C], [C, K]
    # Conditioning fixes the observed coordinates, even when the triple includes r.
    for k, v in ev.items():
        t[:, k] = v
    out = []
    for c in cols:
        p = t[:, list(c)]  # [C, 3]
        cell = np.prod(np.where(CELLS[None] == 1, p[:, None], 1-p[:, None]), -1)  # [C, 8]
        out.append(post @ cell)
    return np.array(out)


def true_lci(q1, q2, e):
    cols, r, ev = triples(e, K), e['refinement_factor'], ev_of(e)
    w = q1.cond_marginal(ev, r)
    mix = w*exact_proj(q2, ev_of(e, 1), cols) + (1-w)*exact_proj(q2, ev_of(e, 0), cols)
    return float((.5*np.abs(exact_proj(q1, ev, cols)-mix).sum(1)).mean()), w


def estimate(q1, q2, e, n, w, rng):
    cols = triples(e, K); c = q1(ev_of(e), n, rng); m = []
    for _ in range(2):
        rv = rng.random(n) < w; x = np.empty((n, K), np.int64)
        for v in (0, 1):
            idx = np.flatnonzero(rv == v)
            if len(idx):
                x[idx] = q2(ev_of(e, v), len(idx), rng)
        m.append(x)
    raw = float((.5*np.abs(proj_hist(c, cols)-proj_hist(m[0], cols)).sum(1)).mean())
    return raw, exlci3(c, m[0], m[1], cols)


def main():
    EDGES = json.loads((RS/'edges_test.json').read_text())
    base = MixtureJoint.load(RUNS/'mixture_data.npz'); out = {}
    for tau in (0.5, 1.0, 3.0):
        q = MixtureJoint(base.log_pi, tau*base.logit_t)
        fams = {'compatible': q}
        for s in (0.5, 1.0):
            g = np.random.default_rng(int(10*s))
            fams[f'incompatible_s{s}'] = MixtureJoint(base.log_pi, tau*(base.logit_t + s*g.standard_normal(base.logit_t.shape)))
        for name, q2 in fams.items():
            truth = [true_lci(q, q2, e) for e in EDGES]
            for n in (100, 250, 500, 2000):
                rng = np.random.default_rng([int(10*tau), n, len(name)])
                est = np.array([[estimate(q, q2, e, n, w, rng) for e, (_, w) in zip(EDGES, truth)] for _ in range(10)])  # [rep, edge, 2]
                key = f'tau{tau}|{name}|n{n}'
                out[key] = {'true': float(np.mean([t for t, _ in truth])), 'raw': float(est[..., 0].mean()),
                            'exlci': float(est[..., 1].mean()), 'sd_exlci_mean': float(est[..., 1].mean(1).std(ddof=1)),
                            'false_flag_rate': float((est[..., 1] > .01).mean()) if name == 'compatible' else None}
                print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[key].items()}, flush=True)
                (RS/'estimator_calibration.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
