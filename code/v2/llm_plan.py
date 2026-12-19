"""Deployed-style LLM planner over the selected attributes: free sampling at temperature 1, JSON parse, reject invalid replies,
overwrite the requested attributes. The instruction carries a schema but NO example record (no gender/attribute prior).

Usage: python llm_plan.py MODEL_DIR SPLIT N_COARSE N_REFINED [INSTRUCTION]
 -> results_v2/llm_plans_{model}_{split}[_{instr}].npz : keys = request json, values = int8 [n, K]; plus stats json.
Resumable: an existing file is extended, never overwritten.
"""
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path
import numpy as np
import torch

from core import ATTRS, DOMAIN, POOL, RS, ev_of, make_edges, prompt  # noqa: E402

INSTR = {
    'population': ('You expand short image requests into complete, realistic specifications of one person.',
                   'Decide every attribute of the person. Keep everything the request states; for each unspecified attribute, '
                   'sample it as for a random person drawn from the population of celebrity photos, so repeated answers vary '
                   'like real people do.'),
    'upsample': ('You are a prompt engineer who rewrites short image captions into detailed, descriptive captions.',
                 'Upsample this caption into a detailed description of the person in the photo. Keep everything the caption '
                 'states and fill in every detail it leaves open.'),
}


WHO = {'cub': ('one bird', 'the bird', 'a random bird drawn from the population of North American bird photos', 'real birds'),
       'sun': ('one photographed place', 'the place', 'a random place drawn from the population of scene photographs', 'real places'),
       'awa2': ('one animal', 'the animal', 'a random animal drawn from the population of wild-animal photos', 'real animals')}
if DOMAIN in WHO:
    one, the, pop, real = WHO[DOMAIN]
    INSTR = {'population': (f'You expand short image requests into complete, realistic specifications of {one}.',
                            f'Decide every attribute of {the}. Keep everything the request states; for each unspecified attribute, '
                            f'sample it as for {pop}, so repeated answers vary like {real} do.'),
             'upsample': ('You are a prompt engineer who rewrites short image captions into detailed, descriptive captions.',
                          f'Upsample this caption into a detailed description of {the} in the photo. Keep everything the caption '
                          'states and fill in every detail it leaves open.')}

def keys():
    return [POOL[n][0] for n in ATTRS]


def schema():
    parts = []
    for n in ATTRS:
        k = POOL[n][0]
        parts.append(f'"{k}": "man" or "woman"' if k == 'gender' else f'"{k}": "yes" or "no"')
    return '{' + ', '.join(parts) + '}'


def chat_text(tok, request, instr, chat_kwargs):
    system, task = INSTR[instr]
    msg = [{'role': 'system', 'content': system},
           {'role': 'user', 'content': f'Request: "{request}".\n{task} Reply with only one JSON object with exactly these '
                                       f'keys and allowed values: {schema()}.'}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **chat_kwargs)


YES = {'yes': 1, 'true': 1, 'no': 0, 'false': 0}
GENDER = {'man': 1, 'male': 1, 'woman': 0, 'female': 0}


def parse(text):
    m = re.search(r'\{.*?\}', text, re.S)
    if m is None:
        return None
    try:
        d = {str(k).strip().lower(): str(v).strip().lower() for k, v in json.loads(m.group(0)).items()}
        out = []
        for n in ATTRS:
            k = POOL[n][0]
            if k == 'gender':
                out.append(GENDER[d[k]])
            elif n == 'No_Beard':
                out.append(1-YES[d[k]])
            else:
                out.append(YES[d[k]])
        return out
    except Exception:
        return None


def requests(split, n_edges):
    if split == 'uncond':  # same-information baseline: the planner asked for a complete record with no request
        return {'{}': ({}, True)}
    reqs = {}
    f = RS/f'edges_{split}.json'  # the saved edge set is authoritative
    if not f.exists():
        raise FileNotFoundError("Run python v2/protocol.py --install first")
    for e in json.loads(f.read_text()):
        for v in (None, 0, 1):
            ev = ev_of(e, v)
            reqs[json.dumps({str(k): ev[k] for k in sorted(ev)})] = (ev, v is None)
    return reqs


def save(out, have, sf, stats):
    """Atomic: a run killed mid-write must not destroy the pool collected so far."""
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, **{k: np.array(v, np.int8) for k, v in have.items()})
    tmp.replace(out)
    sf.write_text(json.dumps(stats))


@torch.no_grad()
def main(model_dir, split, n_coarse, n_refined, instr='population', batch=128, n_edges=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    n_edges = n_edges or {'test': 64, 'validation': 256, 'uncond': 0}[split]
    name = Path(model_dir).name + ('' if instr == 'population' else f'_{instr}')
    shard = os.environ.get('LLM_SHARD')  # "k/N": this process samples every N-th request; merge_shards() joins the parts
    out = RS/(f'llm_plans_{name}_{split}.npz' if not shard else f'llm_plans_{name}_{split}_part{shard.replace("/", "of")}.npz')
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side='left')
    tok.pad_token = tok.pad_token or tok.eos_token
    chat_kwargs = {'enable_thinking': False} if 'qwen3' in model_dir.lower() else {}
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda().eval()
    batch = int(os.environ.get('LLM_BATCH', batch))  # smaller batches for 14B models on a 32 GB card
    reqs = requests(split, n_edges)
    if shard:
        k, N = map(int, shard.split('/'))
        reqs = {key: v for i, (key, v) in enumerate(reqs.items()) if i % N == k}
    have = {k: list(v) for k, v in np.load(out).items()} if out.exists() else {}
    need = {k: (n_coarse if coarse else n_refined) for k, (ev, coarse) in reqs.items()}
    texts = {}
    for k, (ev, _) in reqs.items():
        st, mk = np.zeros(len(ATTRS), int), np.zeros(len(ATTRS), bool)
        for i, v in ev.items():
            st[i], mk[i] = v, True
        texts[k] = chat_text(tok, prompt(st, mk), instr, chat_kwargs)
    stats = {'calls': 0, 'rejected': 0, 'lock_violations': 0, 'requested_values': 0}
    sf = Path(str(out).replace('.npz', '_stats.json'))
    if sf.exists():
        stats = json.load(open(sf))
    t0, step, stalled = time.time(), 0, 0
    while True:
        todo = [k for k in reqs if len(have.get(k, [])) < need[k]]
        if not todo:
            break
        slots = []
        for k in todo:
            slots += [k]*min(need[k]-len(have.get(k, [])) + 4, batch)
            if len(slots) >= batch:
                break
        slots = slots[:batch]
        torch.manual_seed(zlib.crc32(f'{name}|{split}|{step}|{sum(map(len, have.values()))}'.encode()))
        enc = tok([texts[k] for k in slots], return_tensors='pt', padding=True).to('cuda')
        gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             max_new_tokens=24*len(ATTRS), pad_token_id=tok.pad_token_id)
        before = sum(map(len, have.values()))
        for k, g in zip(slots, tok.batch_decode(gen[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
            stats['calls'] += 1
            r = parse(g)
            if r is None:
                stats['rejected'] += 1
                continue
            if len(have.setdefault(k, [])) >= need[k]:
                continue
            ev = reqs[k][0]
            stats['requested_values'] += len(ev)
            stats['lock_violations'] += sum(r[i] != v for i, v in ev.items())
            for i, v in ev.items():  # the request's own attributes are kept, as deployed pipelines do
                r[i] = v
            have[k].append(r)
        stalled = stalled + 1 if before == sum(map(len, have.values())) else 0
        if stalled >= 20:
            save(out, have, sf, stats)
            raise RuntimeError("20 batches with no accepted records. Check model and output format.")
        step += 1
        if step % 20 == 0 or not [k for k in reqs if len(have.get(k, [])) < need[k]]:
            save(out, have, sf, stats)
            done = sum(min(len(have.get(k, [])), need[k]) for k in reqs)
            print(f'{time.time()-t0:.0f}s {done}/{sum(need.values())} rejected {stats["rejected"]}/{stats["calls"]}', flush=True)
    save(out, have, sf, stats)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), int(a[3]), *(a[4:5] or []))


def merge_shards(name, split):
    """Join llm_plans_{name}_{split}_part*of*.npz (and their stats) into the unsharded files."""
    parts = sorted(RS.glob(f'llm_plans_{name}_{split}_part*of*.npz'))
    z = {}
    for p in parts:
        z.update({k: v for k, v in np.load(p).items()})
    np.savez(RS/f'llm_plans_{name}_{split}.npz', **z)
    st = [json.load(open(str(p).replace('.npz', '_stats.json'))) for p in parts]
    (RS/f'llm_plans_{name}_{split}_stats.json').write_text(json.dumps({k: sum(s[k] for s in st) for k in st[0]}))
    print('merged', len(parts), 'parts,', len(z), 'requests')
