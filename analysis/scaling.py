"""One-thread CPU timing from an attribute request to a complete binary plan.

Replay the archived timings and teacher collection totals with NumPy alone:
  python analysis/scaling.py --protocol code/protocol --output scaling.json

Retiming the synthetic controls uses the actual sampler in code/v2/core.py:
  python analysis/scaling.py --benchmark --output local.json
To time the fitted workloads as well, add --fits FIT_DIR containing seed-0
outputs from refit.py. --extract PROJECT_ROOT reads teacher generation logs.
--save-measurements PATH saves the underlying observations from a fresh run.
Wall times are machine dependent. No fitting, teacher calls or rendering occur.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import platform
import re
import sys
from time import perf_counter_ns
import tracemalloc

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np
from paired import DOMAINS, LLMS, protocol, read

HERE = Path(__file__).resolve().parent
FILE = HERE / 'scaling_scores.json.gz'
PROTOCOL = HERE.parent / 'code/protocol'
SEED = 20261212
PASSES = 21
BATCH = 256
SYNTHETIC = sorted({(k,c) for k in (16,32,64,128) for c in (64,256,1024)}
                   | {(k, 16384//k) for k in (16,32,64,128)}
                   | {(12,256),(20,256)})


class Table:
    """Exact dense table of the same mixture, stored once with bit 0 fastest."""
    def __init__(self, model):
        theta = model.logit_t
        self.k = k = theta.shape[1]
        self.values = np.empty(1 << k)
        offset = model.log_pi - np.logaddexp(0., theta).sum(1)
        for start in range(0, len(self.values), 1024):
            index = np.arange(start, start+1024)
            x = ((index[:, None] >> np.arange(k)) & 1).astype(float)
            self.values[index] = np.exp(x @ theta.T + offset).sum(1)
        if not np.all(self.values > 0) or abs(self.values.sum()-1.) > 1e-10:
            raise ArithmeticError('Invalid joint table')
        self.values = self.values.reshape((2,)*k)

    def conditional(self, ev):
        key = tuple(ev.get(j, slice(None)) for j in reversed(range(self.k)))
        p = self.values[key].ravel()
        return p / p.sum()

    def __call__(self, ev, n, rng):
        p = self.conditional(ev)
        codes = rng.choice(len(p), n, p=p)
        free = [j for j in range(self.k) if j not in ev]
        out = np.empty((n, self.k), dtype=np.int64)
        out[:, free] = (codes[:, None] >> np.arange(len(free))) & 1
        for j, v in ev.items():
            out[:, j] = v
        return out


def verify_table(q, table, requests):
    """Independently check all open-bit probabilities for each timed request."""
    largest = 0.
    theta = 1./(1.+np.exp(-q.logit_t))
    for ev in requests:
        marginal = np.exp(q.log_post(ev)) @ theta
        p = table.conditional(ev)
        free = [j for j in range(table.k) if j not in ev]
        for i, j in enumerate(free):
            value = p.reshape(-1, 2, 1 << i)[:,1].sum()
            largest = max(largest, float(abs(value - marginal[j])))
    if largest >= 1e-10:
        raise ArithmeticError('Different conditional marginals')
    return largest


def synthetic_requests(k):
    rng = np.random.default_rng([SEED, k])
    return [{int(i): int(rng.integers(2)) for i in rng.choice(k, k//4, replace=False)}
            for _ in range(32)]


def workload(folder):
    edges, _, keep, _ = protocol(folder)
    requests = [{int(j):v for j,v in e['coarse'].items()} for e,ok in zip(edges,keep) if ok]
    return len(read(folder/'attrs_selected.json')), read(folder/'capacity.json')['selected_C'], requests


def peak_bytes(fn, requests):
    """Maximum traced allocation during a separate call, including returned array."""
    rng = np.random.default_rng(SEED)
    peak = 0
    for ev in requests:
        tracemalloc.start()
        try:
            x = fn(ev, BATCH, rng)
            peak = max(peak, tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        if not (x.shape == (BATCH, fn.k if isinstance(fn, Table) else fn.logit_t.shape[1])
                and np.isin(x,[0,1]).all() and all((x[:,j]==v).all() for j,v in ev.items())):
            raise AssertionError('Sampler violated an observed field or returned invalid records')
    return peak


def time_case(model, requests):
    c, k = model.logit_t.shape
    samplers = {'mixture': model}
    sizes = {'mixture': model.log_pi.nbytes + model.logit_t.nbytes}
    case = dict(k=k, components=c, observed=[len(ev) for ev in requests])
    if k <= 20:
        table = samplers['table'] = Table(model)
        case['max_marginal_error'] = verify_table(model, table, requests)
        sizes['table'] = table.values.nbytes
    rng = np.random.default_rng([SEED, k, c])
    raw = {}
    for name, fn in samplers.items():
        for ev in requests:             # one untimed pass at both sizes
            fn(ev, 1, rng)
            fn(ev, BATCH, rng)
        raw[name] = dict(bytes=sizes[name], peak=peak_bytes(fn, requests), one=[], batch=[])
    # No posterior or conditional CDF is cached between calls. Randomize the
    # request order and the order of full passes over sampler and batch size.
    order = [(name, field, n) for name in samplers for field,n in [('one',1),('batch',BATCH)]]
    for _ in range(PASSES):
        events = [requests[i] for i in rng.permutation(len(requests))]
        rng.shuffle(order)
        for name, field, n in order:
            sample = samplers[name]
            durations = []
            for ev in events:
                start = perf_counter_ns()
                plans = sample(ev, n, rng)
                durations.append(perf_counter_ns()-start)
                del plans
            raw[name][field].append(durations)
    case['measurements'] = raw
    print('K',k,'C',c,'requests',len(requests),'median microseconds',
          {name: round(float(np.median(b['one']))/1000,2) for name,b in raw.items()},flush=True)
    return case


def logs(root):
    """Recover uninterrupted sampling loops, with counts matched to sidecars.

    The generator records one 'call' for each decoded sequence, including
    rejected JSON and good replies generated after a request filled up.
    The timer starts after model loading and includes periodic pool saves.
    """
    out = {}
    for model, tag in [('qwen2.5-3b','qwen'),('llama3.1-8b','llama')]:
        text = (root/'repro/runs_v2'/f'llm_{tag}.log').read_text()
        stats = read(root/'repro/results_v2'/f'llm_plans_{model}_validation_stats.json')
        progress = [list(map(int,m)) for m in re.findall(
            r'(\d+)s\s+(\d+)/112200\s+rejected\s+(\d+)/(\d+)',text)]
        if (not progress or progress[0][-1] != 2560 or
                progress[-1][2:] != [stats['rejected'],stats['calls']]):
            raise ValueError('Teacher log does not match recorded counts')
        out[model] = progress
    return out


def benchmark(folders, fits=None, root=None):
    sys.path.insert(0, str(HERE.parent/'code/v2'))
    from core import MixtureJoint
    cpu = platform.processor() or platform.machine()
    if Path('/proc/cpuinfo').is_file():
        names = re.findall(r'^model name\s*:\s*(.+)$', Path('/proc/cpuinfo').read_text(), re.M)
        if names:
            cpu = names[0]
    result = dict(environment=dict(cpu=cpu, platform=platform.system(), python=platform.python_version(),
                  numpy=np.__version__, threads=1, seed=SEED, passes=PASSES, batch=BATCH), synthetic={})
    if root:
        result['collection'] = logs(root)
    if fits:
        result['fitted'] = {}
        for d in DOMAINS:
            k, c, queries = workload(folders/d)
            result['fitted'][d] = {}
            for m in LLMS:
                with np.load(fits/f'{d}_{m}_seed0.npz') as z:
                    if z['seed'] != 0 or z['steps'] != 4000 or z['conditional_logits'].shape != (c,k):
                        raise ValueError('Expected a seed-0 paired population fit')
                    model = MixtureJoint(z['conditional_log_pi'], z['conditional_logits'])
                result['fitted'][d][m] = time_case(model, queries)
    for k,c in SYNTHETIC:
        rng = np.random.default_rng([SEED, k, c])
        q = MixtureJoint(np.full(c,-np.log(c)), rng.normal(size=(c,k)))
        result['synthetic'][f'{k}x{c}'] = time_case(q, synthetic_requests(k))
    return result


def summarize_case(row, k, c, requests):
    if row['k'] != k or row['components'] != c or row['observed'] != list(map(len,requests)):
        raise ValueError('Workload mismatch')
    result = dict(k=k, components=c, requests=len(requests), dense_table_bytes=8*(1<<k),
                  parameter_count=c*(k+1), observed_mean=float(np.mean(row['observed'])))
    sizes = {'mixture': 8*c*(k+1)}
    if k<=20:
        sizes['table'] = 8*(1<<k)
        if not 0 <= row['max_marginal_error'] < 1e-10:
            raise ValueError('Invalid reference table')
        result['max_marginal_error'] = row['max_marginal_error']
    if row['measurements'].keys() != sizes.keys():
        raise ValueError('Missing a timing control')
    for name, expected in sizes.items():
        values = row['measurements'][name]
        one, batch = [np.asarray(values[f], dtype=np.int64) for f in ('one','batch')]
        if (one.shape != (PASSES, len(requests)) or batch.shape != one.shape
                or min(one.min(),batch.min())<=0 or values['bytes'] != expected
                or values['peak'] < BATCH*k*8):
            raise ValueError('Invalid timing or storage measurement')
        rates = 1e9 * BATCH * len(requests) / batch.sum(1)
        result[name] = dict(model_bytes=expected, peak_batch_allocation_bytes=values['peak'],
            single_p50_us=float(np.median(one)/1000), single_p95_us=float(np.quantile(one,.95)/1000),
            batch_p50_us=float(np.median(batch)/1000), plans_per_second=float(np.median(rates)))
    return result


def summary(raw, folders):
    env = raw['environment']
    if (env['passes'],env['batch'],env['seed'],env['threads']) != (PASSES,BATCH,SEED,1):
        raise ValueError('Mismatched benchmark configuration')
    out = dict(environment=env, synthetic={})
    for k,c in SYNTHETIC:
        key = f'{k}x{c}'
        out['synthetic'][key] = summarize_case(raw['synthetic'][key],k,c,synthetic_requests(k))
    if 'fitted' in raw:
        out['fitted'] = {}
        for d in DOMAINS:
            spec = workload(folders/d)
            out['fitted'][d] = {m:summarize_case(raw['fitted'][d][m],*spec) for m in LLMS}
    if 'collection' in raw:
        accepted = 150 * len(protocol(folders/'celeba')[1])
        out['collection'] = {}
        for m, rows in raw['collection'].items():
            seconds, retained, rejected, decoded = rows[-1]
            if (retained != accepted or decoded-rejected < retained or
                not np.all(np.diff(np.asarray(rows)[:,[0,1,3]],axis=0)>0)):
                raise ValueError('Inconsistent teacher generation log')
            out['collection'][m] = dict(seconds=seconds, retained=retained,
                decoded=decoded, rejected=rejected, surplus=decoded-rejected-retained,
                accepted_per_second=retained/seconds)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path,default=PROTOCOL)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--benchmark',action='store_true')
    ap.add_argument('--fits',type=Path)
    ap.add_argument('--extract',type=Path)
    ap.add_argument('--save-measurements',type=Path)
    args = ap.parse_args()
    if args.benchmark:
        raw = benchmark(args.protocol,args.fits,args.extract)
    else:
        if args.fits or args.extract or args.save_measurements:
            ap.error('Use --benchmark for a new run')
        raw = json.loads(gzip.decompress(FILE.read_bytes()))
    result = summary(raw,args.protocol)
    if args.save_measurements:
        payload = json.dumps(raw,allow_nan=False,separators=(',',':')).encode()
        args.save_measurements.write_bytes(gzip.compress(payload,mtime=0))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
