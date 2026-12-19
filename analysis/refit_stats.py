"""Evaluate the paired CPU fits. The replay requires NumPy only."""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from comparison import logmass
from paired import LLMS, DOMAINS, ci, hist, protocol, read, train, weights
from theory_checks import requests, key, d, tables

FILE = Path(__file__).with_name("refit_scores.json.gz")
METRICS = ('teacher','fidelity','weight','separation','lci','teacher_nll','target_nll')
ARMS = ('pooled','conditional')
SEEDS = tuple(range(5))


def numstates(x):
    return x.astype(np.int64) @ (1 << np.arange(x.shape[1]))


def extract(root, fits, manifest):
    output = {}
    for dom in DOMAINS:
        edges, _, keep, _ = protocol(manifest / dom)
        ids = np.flatnonzero(keep)
        sub = [edges[i] for i in ids]
        folder = root/'repro'/('results_v2' + ('' if dom=='celeba' else '_'+dom))
        assert read(folder/'edges_test.json') == edges
        attrs = read(manifest/dom/'attrs_selected.json')
        tr = train(root, dom, attrs)
        K = tr.shape[1]
        states = ((np.arange(1 << K)[:, None] >> np.arange(K)) & 1).astype(np.int8)
        assert np.array_equal(numstates(states), np.arange(len(states)))
        ref = []
        for edge in sub:
            ev = requests(edge)[0]
            cols = np.array(list(combinations(sorted(set(range(K))-ev.keys()), 3)))
            match = tr[np.all(tr[:, list(ev)] == list(ev.values()), axis=1)]
            assert len(match)==edge['support']
            ref.append((ev, cols, match[:1], numstates(match),
                        sum(hist(x,cols)*len(x) for x in np.array_split(match,1+len(match)//4096))/len(match)))
        output[dom] = {'ids': ids.tolist(), 'models': {}}
        for model in LLMS:
            print('Scoring', dom, model, flush=True)
            with np.load(folder/f'llm_plans_{model}_test.npz') as z:
                obs = {key(json.loads(q)): z[q].astype(np.int8) for q in z}
            teacher = []
            for ev, cols, x, *_ in ref:
                data = obs[key(ev)]
                assert len(data) == (1000 if dom=='celeba' else 500)
                assert np.all(data[:,list(ev)]==x[0,list(ev)])
                teacher.append((numstates(data), hist(data, cols)))
            active = np.unique(np.concatenate([a[0] for a in teacher]+[a[3] for a in ref]))
            scores = {arm: [] for arm in ARMS}
            for seed in SEEDS:
                with np.load(fits/f'{dom}_{model}_seed{seed}.npz') as z:
                    assert z['steps']==4000 and z['batch']==16384 and z['lr']==.05 and z['seed']==seed
                    for arm in ARMS:
                        lp, B = z[arm+'_log_pi'], z[arm+'_logits']
                        assert B.shape == (read(manifest/dom/'capacity.json')['selected_C'], K)
                        assert abs(np.exp(lp).sum()-1)<1e-10
                        tabs = tables(lp,B,sub)
                        lps = np.full(len(states), np.nan)
                        for ix in np.array_split(active, 1+len(active)//1024):
                            v = states[ix] @ B.T + (lp-np.logaddexp(0., B).sum(1))
                            lps[ix] = np.logaddexp.reduce(v, axis=1)
                        rows = []
                        for edge, (w,p,lo,hi), (ev,cols,x,pop,pr), (ts,pt) in zip(sub,tabs,ref,teacher):
                            norm = logmass(lp,B,x,list(ev))[0]
                            nll = [norm-lps[g].mean() for g in (ts,pop)]
                            assert np.isfinite(nll).all() and min(nll)>=0
                            error, contrast = abs(w-edge['q_r1']), d(lo,hi)
                            rows.append([d(p,pt), d(p,pr), error, contrast, error*contrast, *nll])
                        scores[arm].append(rows)
            output[dom]['models'][model] = scores
    with gzip.open(FILE, 'wt') as f:
        json.dump(output, f, allow_nan=False, separators=(',',':'))


def summarize(manifest):
    with gzip.open(FILE, 'rt') as f:
        data = json.load(f)
    result = {}
    for dom in DOMAINS:
        _,_,keep,components = protocol(manifest/dom)
        assert data[dom]['ids'] == np.flatnonzero(keep).tolist()
        W = weights(components[keep])
        result[dom] = {}
        for model in LLMS:
            s = {arm: np.array(data[dom]['models'][model][arm]) for arm in ARMS}
            for x in s.values():
                assert x.shape==(len(SEEDS), int(keep.sum()), len(METRICS))
                assert np.isfinite(x).all() and x.min()>=0 and x[..., :5].max()<=1
                np.testing.assert_allclose(x[...,4],x[...,2]*x[...,3],rtol=1e-11)
            s['delta'] = s['conditional']-s['pooled']
            out = {}
            for k, x in s.items():
                avg = x.mean(axis=0)
                out[k] = {metric: ci(a.mean(),b) for metric,a,b in zip(METRICS,avg.T,(W@avg).T)}
                out[k+'_by_seed'] = dict(zip(METRICS, x.mean(axis=1).T.tolist()))
            out['simultaneous'] = {key: ci(v.mean(), W@v, .05/24) for key,v in
                                   zip(METRICS[:2],s['delta'].mean(axis=0).T[:2])}
            result[dom][model] = out
    return result


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol', type=Path, default=Path(__file__).resolve().parents[1]/'code/protocol')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--extract', type=Path)
    ap.add_argument('--fits', type=Path)
    args = ap.parse_args()
    if args.extract:
        if not args.fits:
            ap.error('Specify --fits containing the outputs from refit.py')
        extract(args.extract, args.fits, args.protocol)
    args.output.write_text(json.dumps(summarize(args.protocol), indent=2, allow_nan=False)+'\n')
