"""Learned completion families at K attributes.

AnyOrderNet  : arbitrary-conditioning network (ACE / any-order AR family), trained on TRAIN records with random observed sets.
               As a planner it completes each request on its own: unobserved coordinates are sampled one at a time in a fresh
               random order per sample (order-agnostic sampling). It is NOT one joint.
distill_mixture: sample-based projective distillation: fit a MixtureJoint q to samples of any planner on a set of requests,
               max  sum_S mean_{x ~ planner(.|a_S)} log q(x_unspecified | a_S)  =  log q(x) - log q(a_S).
"""
import numpy as np
import torch
import torch.nn as nn

import sys
from core import MixtureJoint


class AnyOrderNet(nn.Module):
    def __init__(self, k, width=512):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Linear(2*k, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, k))

    def forward(self, x, m):
        return self.net(torch.cat([x*m, m], -1))


def train_anyorder(data, width=512, steps=30000, seed=0, dev='cuda'):
    torch.manual_seed(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    k = data.shape[1]
    model, x = AnyOrderNet(k, width).to(dev), torch.tensor(data, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        b = x[torch.randint(len(x), (2048,), generator=g, device=dev)]
        size = torch.randint(0, k, (2048, 1), generator=g, device=dev)
        m = (torch.rand(2048, k, generator=g, device=dev).argsort(1) < size).float()
        loss = nn.functional.binary_cross_entropy_with_logits(model(b, m), b, weight=1-m, reduction='sum')/(1-m).sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model.eval()


class AnyOrderSampler:
    def __init__(self, model, dev='cuda'):
        self.model, self.dev = model, dev

    @torch.no_grad()
    def __call__(self, ev, n, rng):
        k = self.model.k
        x = torch.zeros(n, k, device=self.dev); m = torch.zeros(n, k, device=self.dev)
        for i, v in ev.items():
            x[:, i], m[:, i] = v, 1
        free = [i for i in range(k) if i not in ev]
        order = torch.tensor(np.argsort(rng.random((n, len(free))), 1), device=self.dev)
        free_t = torch.tensor(free, device=self.dev)
        u = torch.tensor(rng.random((n, len(free))), device=self.dev, dtype=torch.float32)
        rows = torch.arange(n, device=self.dev)
        for s in range(len(free)):
            j = free_t[order[:, s]]
            p = torch.sigmoid(self.model(x, m)[rows, j])
            x[rows, j] = (u[:, s] < p).float(); m[rows, j] = 1
        return x.long().cpu().numpy()


def mixture_logq(log_pi, logit_t, x, obs_mask):
    """log q(x_O) for each row, O given by obs_mask (float 0/1), under a torch mixture."""
    lb = -nn.functional.softplus(torch.where(x[:, None, :] == 1, -logit_t[None], logit_t[None]))  # [B, C, K]
    return torch.logsumexp(log_pi.log_softmax(0)[None] + (lb*obs_mask[:, None, :]).sum(-1), 1)


def distill_mixture(samples, C=512, steps=4000, lr=.05, seed=0, dev="cuda", batch=16384, init=None, group_w=None):
    """samples: list of (ev dict, int array [n, K]). Every sample's requested coordinates equal ev.
    group_w: optional total weight of each group (default: every request weighs equally)."""
    if not samples or steps < 1 or batch < 1 or C < 1:
        raise ValueError("Expected nonempty groups and positive steps, batch, and C")
    for ev, s in samples:
        if s.ndim != 2 or not len(s) or not np.all((s == 0) | (s == 1)):
            raise ValueError("Expected nonempty matrices of binary states")
        if not np.all(s[:, list(ev)] == list(ev.values())):
            raise ValueError("Training record violates its conditioning request")
    torch.manual_seed(seed)
    X = torch.tensor(np.concatenate([s for _, s in samples]), dtype=torch.float32, device=dev)
    K = X.shape[1]
    M = torch.zeros_like(X)
    w = []
    o = 0
    for ev, s in samples:  # each request weighs equally, whatever its sample count
        M[o:o+len(s), list(ev)] = 1; w.append(np.full(len(s), 1/len(s))); o += len(s)
    gw = np.full(len(samples), 1/len(samples)) if group_w is None else np.asarray(group_w, float)/np.sum(group_w)
    w = torch.tensor(np.concatenate([wi*g for wi, g in zip(w, gw)]), dtype=torch.float32, device=dev)
    if init is None:
        log_pi = torch.zeros(C, device=dev)
        logit_t = torch.randn(C, K, device=dev)
    else:
        log_pi, logit_t = (torch.tensor(a, dtype=torch.float32, device=dev) for a in (init.log_pi, init.logit_t))
    log_pi.requires_grad_(); logit_t.requires_grad_()
    opt = torch.optim.Adam([log_pi, logit_t], lr)
    g = torch.Generator(device=dev).manual_seed(seed)
    for it in range(steps):
        idx = torch.multinomial(w, min(batch, len(w)), replacement=True, generator=g)
        x, m = X[idx], M[idx]
        loss = -(mixture_logq(log_pi, logit_t, x, torch.ones_like(m)) - mixture_logq(log_pi, logit_t, x, m)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return MixtureJoint(log_pi.detach().log_softmax(0).cpu().numpy(), logit_t.detach().cpu().numpy()), float(loss.detach())
