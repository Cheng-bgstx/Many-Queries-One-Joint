"""Fresh matched pairs of CPU fits on four domains. Only the validation pools are read.

python analysis/refit.py --root /path/to/project --out /path/to/new-run --domain sun --model llama3.1-8b --seed 0
See code/README.md for the complete grid. No CUDA, rendering or API calls.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch.nn.functional import softplus

from paired import DOMAINS, LLMS
from theory_checks import key, requests

PROTOCOL = Path(__file__).resolve().parents[1] / 'code' / 'protocol'
STEPS, BATCH, RATE = 4000, 16384, .05


def encode(root, domain, model):
    folder = PROTOCOL / domain
    edges = json.loads((folder / 'edges_validation.json').read_text())
    keys = list(dict.fromkeys(key(q) for e in edges for q in requests(e)))
    path = root / 'repro' / ('results_v2' + ('' if domain == 'celeba' else '_' + domain))
    with np.load(path / f'llm_plans_{model}_validation.npz') as z:
        pools = {key(json.loads(k)): z[k] for k in z}
    assert set(pools) == set(keys)
    n = (50 if model == 'qwen3-8b' else 150) if domain == 'celeba' else 25
    width = pools[keys[0]].shape[1]
    target = np.zeros((len(keys), width), np.float32)
    mask = np.zeros_like(target)
    for j, q in enumerate(keys):
        assert pools[q].shape == (n, width)
        for i, v in q:
            assert (pools[q][:, i] == v).all()
            target[j, i], mask[j, i] = v, 1
    records = np.concatenate([pools[q] for q in keys])
    assert np.isin(records, [0, 1]).all()
    # A complete-state log probability is shared across all occurrences, even
    # if they came from different requests. The conditioning term is per key.
    states, inv = np.unique(records, axis=0, return_inverse=True)
    st = torch.as_tensor(states, dtype=torch.float32)
    return (st, torch.from_numpy(inv.reshape(-1)).long(), n,
            torch.from_numpy(target), torch.from_numpy(mask))


def scores(a, b, x, obs=None):
    # log Pr(x_O|c) = x_O B^T - 1_O softplus(B)^T with unobserved x zeroed.
    bias = softplus(b)
    lp = a.log_softmax(0)
    if obs is None:
        return torch.logsumexp(torch.addmm(lp - bias.sum(1), x, b.T), dim=1)
    return torch.logsumexp(torch.addmm(lp, x, b.T) - obs @ bias.T, dim=1)


def test_gradient():
    """Compare grouped losses and gradients against ungrouped record-by-record evaluation."""
    for cond in (True, False):
        rng = torch.Generator().manual_seed(100)
        a, b = [torch.randn(size, generator=rng, dtype=torch.float64, requires_grad=True)
                for size in ((7,), (7, 5))]
        x = torch.randint(2, (17, 5), generator=rng).double().repeat_interleave(3, dim=0)
        m = torch.randint(2, x.shape, generator=rng).double() if cond else torch.zeros_like(x)
        z, counts = torch.unique(x, dim=0, return_counts=True)
        u, mult = torch.unique(torch.cat([m*x, m], dim=1), dim=0, return_counts=True)
        grouped = (mult.double() @ scores(a, b, u[:, :5], u[:, 5:]) -
                   counts.double() @ scores(a, b, z)) / len(x)
        lb = -softplus(torch.where(x[:, None, :] == 1, -b, b))
        direct = (torch.logsumexp(a.log_softmax(0) + (lb*m[:, None]).sum(2), 1) -
                  torch.logsumexp(a.log_softmax(0) + lb.sum(2), 1)).mean()
        for left, right in zip((grouped, *torch.autograd.grad(grouped, (a,b))),
                               (direct, *torch.autograd.grad(direct, (a,b)))):
            torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)


def fit(root, out, domain, model, seed):
    c = json.loads((PROTOCOL / domain / 'capacity.json').read_text())['selected_C']
    st, inv, n, target, mask = encode(root, domain, model)
    out.mkdir(parents=True, exist_ok=True)
    file = out / f'{domain}_{model}_seed{seed}.npz'
    if file.exists():
        raise FileExistsError(file)
    size = min(len(inv), BATCH)
    # Every group contains the same number of replies within a fit.
    generator = torch.Generator().manual_seed(seed)
    init = torch.randn((c, st.shape[1]), generator=torch.Generator().manual_seed(seed))
    params = [(torch.zeros(c, requires_grad=True), init.clone().requires_grad_()) for _ in range(2)]
    opts = [torch.optim.Adam(p, lr=RATE) for p in params]
    name = f'{domain}/{model}/{seed}'
    start = monotonic()
    for step in range(1, STEPS+1):
        indices = torch.randint(len(inv), (size,), generator=generator)
        counts = torch.bincount(inv[indices], minlength=len(st)).float() / size
        groups = torch.bincount(indices // n, minlength=len(mask)).float() / size
        losses = []
        for k, ((a, b), opt) in enumerate(zip(params, opts)):
            opt.zero_grad(set_to_none=True)
            loss = -counts @ scores(a, b, st)
            if k == 1:
                loss = loss + groups @ scores(a, b, target, mask)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if step in (100, 1000, 2000, 4000):
            print(name, step, 'seconds', round(monotonic()-start, 2), 'losses', losses, flush=True)
            assert np.isfinite(losses).all()
    with torch.no_grad():
        arrays = {f'{arm}_{key}': y.double().numpy()
                  for (a,b), arm in zip(params, ('pooled', 'conditional'))
                  for key, y in [('log_pi', a.double().log_softmax(0)), ('logits', b)]}
    with file.open('xb') as f:
        np.savez_compressed(f, **arrays, steps=STEPS, batch=size, lr=RATE, seed=seed, records=len(inv))


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--domain', choices=DOMAINS, required=True)
    ap.add_argument('--model', choices=LLMS, required=True)
    ap.add_argument('--seed', type=int, required=True)
    torch.set_num_threads(1)
    test_gradient()
    fit(**vars(ap.parse_args()))
