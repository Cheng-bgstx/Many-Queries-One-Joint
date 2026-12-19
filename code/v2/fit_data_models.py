"""Data-trained completers on the K=16 TRAIN records (no test data):
 mixture joint by EM (components selected on validation log-likelihood) -> runs_v2/mixture_data.npz
 any-order net (per-query completer)                                  -> runs_v2/anyorder_w512.pt
"""
import json
import numpy as np
import torch
import sys
from core import RUNS, labels, MixtureJoint
from joints import train_anyorder


def em_torch(x, C, iters=300, seed=0, eps=1e-3, dev='cuda'):
    g = torch.Generator(device=dev).manual_seed(seed)
    X = torch.tensor(x, dtype=torch.float64, device=dev)
    t = (X[torch.randint(len(X), (C,), generator=g, device=dev)]*.6+.2+.05*torch.randn(C, X.shape[1], generator=g, device=dev,
                                                                                          dtype=torch.float64)).clamp(eps, 1-eps)
    pi = torch.full((C,), 1/C, dtype=torch.float64, device=dev)
    for _ in range(iters):
        ll = pi.log() + X @ t.log().T + (1-X) @ (1-t).log().T
        R = (ll - ll.logsumexp(1, keepdim=True)).exp()
        nk = R.sum(0) + 1e-9
        pi, t = nk/nk.sum(), ((R.T @ X)/nk[:, None]).clamp(eps, 1-eps)
    return MixtureJoint(pi.log().cpu().numpy(), (t.log()-(1-t).log()).cpu().numpy())


def loglik(mj, x):
    # Avoid allocating a full [162770,1024,16] float64 array.
    if len(x) > 256:
        return sum(len(b) * loglik(mj, b) for b in (x[i:i+256] for i in range(0, len(x), 256))) / len(x)
    lb = -np.logaddexp(0, np.where(x[:, None, :] == 1, -mj.logit_t[None], mj.logit_t[None])).sum(-1)
    return float(np.logaddexp.reduce(mj.log_pi[None] + lb, 1).mean())


if __name__ == '__main__':
    tr, va = labels('train'), labels('validation')
    res, best = {}, None
    for C in (64, 256, 1024):
        mj = em_torch(tr, C)
        res[C] = {'train_ll': loglik(mj, tr), 'val_ll': loglik(mj, va)}
        print(C, res[C], flush=True)
        if best is None or res[C]['val_ll'] > res[best[0]]['val_ll']:
            best = (C, mj)
    best[1].save(RUNS/'mixture_data.npz')
    (RUNS/'mixture_data.json').write_text(json.dumps({'selected_C': best[0], 'by_C': res}, indent=1))
    model = train_anyorder(tr)
    torch.save(model.state_dict(), RUNS/'anyorder_w512.pt')
    print('done', flush=True)
