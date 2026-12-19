"""Run a small CPU distillation and independently verify the conditioning identity.

The synthetic planner fixes bit 0 to one. Without a request for bit 1, it couples
bits 1 and 2. When asked for bit 1, it reverses that coupling. Every output still
agrees with the request. At the population level the two distributions have
disjoint supports, so their TV is exactly one.
"""
import itertools
import json
import numpy as np
import torch
from core import edge_streams, ev_of, exlci3, triples
from estimator_calibration import exact_proj
from joints import distill_mixture, mixture_logq

EDGE = {'coarse': {'0': 1}, 'refinement_factor': 1}
K = 4
COLS = triples(EDGE, K)


def planner(ev, n, rng):
    x = rng.integers(2, size=(n, K))
    for i, v in ev.items():
        x[:, i] = v
    x[:, 2] = x[:, 1] ^ int(1 in ev)
    return x


def enumerate_projection(q, ev):
    """A separate implementation, enumerating all 16 states to test the fast routine."""
    x = np.array(list(itertools.product((0, 1), repeat=K)))
    p = 1 / (1 + np.exp(-q.logit_t))
    joint = np.prod(np.where(x[:, None, :], p[None], 1 - p[None]), axis=2) @ np.exp(q.log_pi)
    joint /= joint.sum()
    selected = np.all(x[:, list(ev)] == list(ev.values()), axis=1)
    marginal = joint[selected].sum()
    c = np.bincount(x[selected, 1:] @ np.array([1, 2, 4]), weights=joint[selected] / marginal, minlength=8)
    np.testing.assert_allclose(c, exact_proj(q, ev, COLS)[0], atol=1e-12)
    y = torch.tensor(x[selected], dtype=torch.float64)
    mask = torch.zeros_like(y)
    mask[:, list(ev)] = 1
    args = torch.tensor(q.log_pi), torch.tensor(q.logit_t), y
    objective = mixture_logq(*args, torch.ones_like(y)) - mixture_logq(*args, mask)
    np.testing.assert_allclose(objective.numpy(), np.log(joint[selected] / marginal), atol=1e-12)
    return c


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2027)
    requests = [ev_of(EDGE, v) for v in (None, 0, 1)]
    samples = [(ev, planner(ev, 512, rng)) for ev in requests]
    q, loss = distill_mixture(samples, C=8, steps=250, batch=128, dev="cpu", seed=0)
    if not np.isfinite(loss):
        raise ArithmeticError('Non-finite loss')
    for ev in requests:
        draws = q(ev, 64, rng)
        np.testing.assert_array_equal(draws[:, list(ev)], np.tile(list(ev.values()), (len(draws), 1)))
    coarse, neg, pos = [enumerate_projection(q, ev) for ev in requests]
    weight = q.cond_marginal(requests[0], 1)
    np.testing.assert_allclose(coarse[1::2].sum(), weight, atol=1e-12)
    exact_tv = float(.5 * np.abs(coarse - (1-weight)*neg - weight*pos).sum())
    np.testing.assert_allclose(exact_tv, 0, atol=1e-12)
    def audit(f, w):
        return exlci3(*edge_streams(f, EDGE, 4096, rng, w), COLS)
    print(json.dumps(dict(teacher_projected_tv=1., joint_projected_tv=exact_tv,
                          teacher_exlci3=audit(planner, .5), joint_exlci3=audit(q, weight),
                          internal_weight=weight, final_batch_nll=loss), indent=2))


if __name__ == '__main__':
    main()
