"""Sharded local GPU parser for free-text captions (reuses freetext_plan.py conventions).

Usage:
  python freetext_local_parse.py parse PARSER_DIR MODEL SPLIT SHARD_IDX NUM_SHARDS [--batch 256]
  python freetext_local_parse.py merge MODEL SPLIT NUM_SHARDS
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

from core import ATTRS, RS  # noqa: E402
from freetext_plan import PARSE_SYS, load, parse_text  # noqa: E402
from llm_plan import parse, requests, save  # noqa: E402


@torch.no_grad()
def run_shard(parser_dir, model, split, shard_idx, num_shards, batch=256):
    caps = json.load(open(RS / f'captions_{model}_{split}.json'))
    reqs = requests(split, {'test': 64, 'validation': 256}[split])
    all_keys = list(reqs.keys())
    my_keys = [k for idx, k in enumerate(all_keys) if idx % num_shards == shard_idx]

    name = f'{model}_freetext'
    out = RS / f'llm_plans_{name}_{split}_s{shard_idx}of{num_shards}.npz'
    sf = RS / f'llm_plans_{name}_{split}_s{shard_idx}of{num_shards}_stats.json'

    tok, m = load(parser_dir)
    have = {k: list(v) for k, v in np.load(out).items()} if out.exists() else {}
    stats = json.load(open(sf)) if sf.exists() else {
        'calls': 0, 'rejected': 0, 'lock_violations': 0, 'requested_values': 0,
        'parser': Path(parser_dir).name, 'shard': f'{shard_idx}/{num_shards}',
    }
    done_n = {k: stats.get(f'n|{k}', 0) for k in my_keys}
    jobs = [(k, i) for k in my_keys for i in range(done_n[k], len(caps.get(k, [])))]
    print(f'shard {shard_idx}/{num_shards} {split}: {len(my_keys)} keys, {len(jobs)} remaining captions', flush=True)

    t0 = time.time()
    for s in range(0, len(jobs), batch):
        chunk = jobs[s:s + batch]
        prompts = [
            tok.apply_chat_template(
                [{'role': 'system', 'content': PARSE_SYS},
                 {'role': 'user', 'content': parse_text(caps[k][i])}],
                tokenize=False, add_generation_prompt=True,
            )
            for k, i in chunk
        ]
        enc = tok(prompts, return_tensors='pt', padding=True).to('cuda')
        g = m.generate(**enc, do_sample=False, max_new_tokens=220, pad_token_id=tok.pad_token_id)
        decoded = tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        for (k, i), t in zip(chunk, decoded):
            stats['calls'] += 1
            stats[f'n|{k}'] = i + 1
            r = parse(t)
            if r is None:
                stats['rejected'] += 1
                continue
            ev = reqs[k][0]
            stats['requested_values'] += len(ev)
            stats['lock_violations'] += sum(r[j] != v for j, v in ev.items())
            for j, v in ev.items():
                r[j] = v
            have.setdefault(k, []).append(r)
        if ((s // batch) % 10 == 0) or (s + batch >= len(jobs)):
            save(out, have, sf, stats)
            elapsed = time.time() - t0
            rate = (s + len(chunk)) / max(elapsed, 1e-6)
            print(f'{elapsed:.0f}s shard {shard_idx}/{num_shards} {split}: {s+len(chunk)}/{len(jobs)} '
                  f'({rate:.1f}/s) rejected={stats["rejected"]}', flush=True)
    print(f'done shard {shard_idx}/{num_shards} {split}', {k: v for k, v in stats.items() if '|' not in k}, flush=True)


def merge_shards(model, split, num_shards):
    name = f'{model}_freetext'
    out = RS / f'llm_plans_{name}_{split}.npz'
    sf = RS / f'llm_plans_{name}_{split}_stats.json'
    have = {}
    stats = {'calls': 0, 'rejected': 0, 'lock_violations': 0, 'requested_values': 0}
    for s in range(num_shards):
        p = RS / f'llm_plans_{name}_{split}_s{s}of{num_shards}.npz'
        sp = RS / f'llm_plans_{name}_{split}_s{s}of{num_shards}_stats.json'
        z = np.load(p)
        for k in z.files:
            have[k] = list(z[k])
        st = json.load(open(sp))
        for k in ('calls', 'rejected', 'lock_violations', 'requested_values'):
            stats[k] += int(st.get(k, 0))
        if 'parser' in st:
            stats['parser'] = st['parser']
        for k, v in st.items():
            if '|' in k:
                stats[k] = v
    save(out, have, sf, stats)
    lens = [len(v) for v in have.values()]
    print(f'merged {split}: keys={len(have)} min/med/max={(min(lens), sorted(lens)[len(lens)//2], max(lens))} '
          f'stats={{k: v for k, v in stats.items() if "|" not in k}}', flush=True)
    print({k: v for k, v in stats.items() if '|' not in k}, flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'parse':
        ap = argparse.ArgumentParser()
        ap.add_argument('parser_dir')
        ap.add_argument('model')
        ap.add_argument('split')
        ap.add_argument('shard_idx', type=int)
        ap.add_argument('num_shards', type=int)
        ap.add_argument('--batch', type=int, default=256)
        a = ap.parse_args(sys.argv[2:])
        run_shard(a.parser_dir, a.model, a.split, a.shard_idx, a.num_shards, batch=a.batch)
    elif cmd == 'merge':
        merge_shards(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        raise ValueError(cmd)
