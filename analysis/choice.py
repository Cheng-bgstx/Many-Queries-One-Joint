"""Can CLIP select a better rendering of a fixed plan for another reader?

    python analysis/choice.py --protocol code/protocol --output choice.json
    python analysis/choice.py --extract PROJECT_ROOT --protocol code/protocol --output choice.json

The released histograms contain candidate scores and counts, without images,
plans or bit labels. Each row holds the CLIP Hamming error, VLM exact lock
and number of matching VLM bits for candidate A, then the three numbers for
candidate B and the pair count. The selector sees only CLIP error. Both
random choice and random resolution of ties are integrated exactly.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import zlib

from paired import ci, protocol, read, weights
from channel import save
import numpy as np

HERE = Path(__file__).resolve().parent
FILE = HERE / 'choice_scores.json.gz'
PROTOCOL = HERE.parent / 'code/protocol'
MODEL = 'llama3.1-8b'
ARMS = {'expansion':'expand', 'conditional':'dist'}
STREAMS = ('coarse','mix1','mix2')
SCOPES = {'coarse':STREAMS[:1], 'all':STREAMS}
METRICS = ('lock','bit_accuracy')
N, K = 100, 16
FAMILY = len(ARMS)*len(SCOPES)*len(METRICS)


def binary(values, shape):
    if values.shape != shape or not np.isin(values, (0,1)).all():
        raise ValueError('Unexpected shape, missing reading or nonbinary field')
    return values


def match(plans):
    """Pair occurrences 1 with 2, 3 with 4, etc. within each complete plan."""
    waiting = {}
    pairs = []
    for i, row in enumerate(plans):
        key = tuple(row)
        if key in waiting:
            pairs.append([waiting.pop(key), i])
        else:
            waiting[key] = i
    result = np.asarray(pairs, dtype=int).reshape(-1,2)
    if (not len(result) or len(np.unique(result)) != result.size
            or not np.array_equal(plans[result[:,0]], plans[result[:,1]])):
        raise ValueError('Missing or invalid rendering pairs')
    return result


def histogram(plans, clip, vlm, required):
    pairs = match(plans)
    error = (clip != plans).sum(1)
    correct = vlm == plans
    lock = correct[:, required].all(1)
    values = np.column_stack((error, lock, correct.sum(1)))
    rows, freq = np.unique(values[pairs].reshape(-1,6), axis=0, return_counts=True)
    return np.column_stack((rows, freq)).tolist()


def extract(root, folder):
    """Replay Stage A using original pool offsets, branch draws and mixture seed."""
    sys.path.insert(0, str(HERE.parent/'code/v2'))
    from core import MixtureJoint, ev_of
    rs = root/'repro/results_v2'
    runs = root/'repro/runs_v2'
    edges, _, keep, _ = protocol(folder/'celeba')
    if (read(rs/'edges_test.json') != edges or
            read(rs/'edges_validation.json') != read(folder/'celeba/edges_validation.json') or
            read(runs/'attrs_selected.json') != read(folder/'celeba/attrs_selected.json')):
        raise ValueError('Mismatched CelebA protocol')
    with np.load(rs/f'llm_plans_{MODEL}_test.npz') as z:
        pools = {tuple(sorted((int(k),v) for k,v in json.loads(q).items())):z[q] for q in z}
    with np.load(runs/f'mixture_{MODEL}_distilled.npz') as z:
        mixture = MixtureJoint(z['log_pi'],z['logit_t'])
    output = {}
    for label, suffix in ARMS.items():
        arm = MODEL+'_'+suffix
        used = defaultdict(int)
        def draw(ev, size, rng):
            if label == 'conditional':
                return mixture(ev,size,rng)
            key = tuple(sorted(ev.items()))
            start = used[key]
            used[key] += size
            return pools[key][start:start+size]

        output[label] = {}
        with np.load(rs/f'plans_{arm}.npz') as original:
            # Reproduce even the excluded edges, since expansion consumes pool
            # offsets in the original order. Only disjoint edges enter scoring.
            for e in edges[:32]:
                i = e['id']
                rv = np.random.default_rng([i,99])
                rng = np.random.default_rng([i,zlib.crc32(arm.encode())%997])
                source = {}
                for j,s in enumerate(STREAMS):
                    if not j:
                        x = draw(ev_of(e),500,rng)
                    else:
                        branch = rv.random(500) < e['q_r1']
                        np.testing.assert_array_equal(branch, original[f'e{i}_rv{j}'])
                        x = np.empty((500,K), dtype=np.int64)
                        for v in (0,1):
                            pos = branch == v
                            if pos.any():
                                x[pos] = draw(ev_of(e,v), int(pos.sum()), rng)
                        np.testing.assert_array_equal(x[:,e['refinement_factor']], branch)
                    binary(x, (500,K))
                    np.testing.assert_array_equal(x, original[f'e{i}_{s}'])
                    if any((x[:,k] != v).any() for k,v in ev_of(e).items()):
                        raise ValueError('Plan violates its request')
                    source[s] = x[:N]
                if not keep[i]:
                    continue
                rows = {}
                name = f'edge{i:03}.npz'
                with np.load(rs/f'img_vlm_{arm}'/name) as both, np.load(rs/f'img_sdxl-turbo_{arm}'/name) as main:
                    for j,s in enumerate(STREAMS):
                        clip = binary(both['clip_'+s], (N,K))
                        vlm = binary(both['dec_'+s], (N,K))
                        np.testing.assert_array_equal(clip, main['dec_'+s][:N])
                        fixed = list(ev_of(e))
                        if j:
                            fixed.append(e['refinement_factor'])
                        rows[s] = histogram(source[s],clip,vlm,fixed)
                output[label][str(i)] = rows
    return output


def outcomes(records):
    a = np.asarray(records)
    if (a.ndim != 2 or a.shape[1] != 7 or a.dtype.kind != 'i' or a.min() < 0
            or a[:,[1,4]].max()>1 or a[:,:6].max()>K or a[:,6].min()<1):
        raise ValueError('Invalid histogram')
    n = a[:,6]
    if n.sum()>N//2:
        raise ValueError('Candidate reused')
    first, second = a[:,1:3]/[1,K], a[:,4:6]/[1,K]
    random = (first+second)/2
    preference = np.sign(a[:,3]-a[:,0])
    selected = random + preference[:,None]*(first-second)/2
    # Keep sums so every pair counts equally within a parent across streams.
    return np.r_[n.sum(), n[preference==0].sum(), n@random, n@selected]


def summary(data, folder):
    _, _, keep, group = protocol(folder/'celeba')
    ids = np.flatnonzero(keep[:32])
    w = weights(group[ids])
    result = dict(requests=len(ids), clusters=len(np.unique(group[ids])), per_stream=N)
    if len(ids) != 26 or data.keys() != ARMS.keys():
        raise ValueError('Unexpected arm or subset')
    def intervals(values, alpha=.05):
        return {metric:ci(x.mean(),w@x,alpha) for metric,x in zip(METRICS,values.T)}
    for arm in ARMS:
        saved = data[arm]
        if set(saved) != set(map(str,ids)):
            raise ValueError('Missing edge')
        result[arm] = {}
        for scope, streams in SCOPES.items():
            x = np.array([sum(outcomes(saved[str(i)][s]) for s in streams) for i in ids])
            counts = x[:,0,None]
            random = x[:,2:4]/counts
            selected = x[:,4:6]/counts
            diff = selected-random
            available = N*len(ids)*len(streams)
            result[arm][scope] = dict(
                pairs=int(counts.sum()), available=available, coverage=float(2*counts.sum()/available),
                min_pairs=int(counts.min()), max_pairs=int(counts.max()), ties=int(x[:,1].sum()),
                random=intervals(random), selected=intervals(selected), delta=intervals(diff),
                simultaneous=intervals(diff,.05/FAMILY))
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path,default=PROTOCOL)
    ap.add_argument('--extract',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args = ap.parse_args()
    if args.extract:
        scores = extract(args.extract,args.protocol)
        summary(scores,args.protocol)
        payload = json.dumps(scores,allow_nan=False,separators=(',',':')).encode()
        save(FILE,gzip.compress(payload,mtime=0))
    result = summary(json.loads(gzip.decompress(FILE.read_bytes())),args.protocol)
    save(args.output,(json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
