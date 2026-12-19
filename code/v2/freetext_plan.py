"""Free-text prompt upsampling (audit item): the LLM writes an unconstrained natural-language caption, as a deployed prompt
rewriter does; a separate parser LLM (greedy) reads the caption into the 16 attributes. Attributes the caption does not
state are read as absent (that is what the caption asks the renderer for), gender/age as the parser judges; requested
attributes are then overwritten as in the JSON protocol. The resulting pools have the format of llm_plan.py, so
distill.py / plans.py / internal_audit.py treat '{model}_freetext' like any planner.

  python freetext_plan.py gen   MODEL_DIR SPLIT N_COARSE N_REFINED   -> results_v2/captions_{model}_{split}.json
  python freetext_plan.py parse PARSER_DIR MODEL SPLIT               -> results_v2/llm_plans_{model}_freetext_{split}.npz
"""
import json
import os
import sys
import time
import zlib
from pathlib import Path
import numpy as np
import torch

from core import ATTRS, POOL, RS, prompt  # noqa: E402
from llm_plan import parse, requests, save, schema  # noqa: E402

GEN_SYS = 'You are a prompt engineer who expands short image requests into detailed captions for a text-to-image model.'
GEN_TASK = ('Write one detailed caption (one or two sentences, at most 60 words) for a portrait photo that fulfils this request, '
            'describing the person\'s appearance. Reply with the caption only.')
PARSE_SYS = 'You read image captions and report which attributes they describe.'


def parse_text(caption):
    return (f'Caption: "{caption}"\nFor each attribute answer "yes" only if the caption states or clearly implies it, otherwise '
            f'"no"; for gender and age give your best reading of the caption. Reply with only one JSON object with exactly these '
            f'keys and allowed values: {schema()}.')


def load(model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side='left'); tok.pad_token = tok.pad_token or tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    return tok, m


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj)); tmp.replace(path)


@torch.no_grad()
def gen(model_dir, split, n_coarse, n_refined, batch=64):
    name = Path(model_dir).name; out = RS/f'captions_{name}_{split}.json'
    tok, model = load(model_dir)
    reqs = requests(split, {'test': 64, 'validation': 256}[split])
    have = json.load(open(out)) if out.exists() else {}
    need = {k: (n_coarse if c else n_refined) for k, (_, c) in reqs.items()}
    text = {}
    for k, (ev, _) in reqs.items():
        st, mk = np.zeros(len(ATTRS), int), np.zeros(len(ATTRS), bool)
        for i, v in ev.items():
            st[i], mk[i] = v, True
        req = prompt(st, mk).replace('a head-and-shoulders portrait photo of ', '').replace(', centered, looking at the camera, plain background', '')
        text[k] = tok.apply_chat_template([{'role': 'system', 'content': GEN_SYS},
                                           {'role': 'user', 'content': f'Request: "{req}".\n{GEN_TASK}'}],
                                          tokenize=False, add_generation_prompt=True)
    t0, step = time.time(), 0
    while True:
        todo = [k for k in reqs if len(have.get(k, [])) < need[k]]
        if not todo:
            break
        slots = []
        for k in todo:
            slots += [k]*min(need[k]-len(have.get(k, [])), batch)
            if len(slots) >= batch:
                break
        slots = slots[:batch]
        torch.manual_seed(zlib.crc32(f'{name}|{split}|{step}|{sum(map(len, have.values()))}'.encode()))
        enc = tok([text[k] for k in slots], return_tensors='pt', padding=True).to('cuda')
        g = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=110, pad_token_id=tok.pad_token_id)
        for k, c in zip(slots, tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
            have.setdefault(k, []).append(c.strip().strip('"'))
        step += 1
        if step % 10 == 0:
            atomic_json(out, have)
            print(f'{time.time()-t0:.0f}s {sum(min(len(have.get(k, [])), need[k]) for k in reqs)}/{sum(need.values())}', flush=True)
    atomic_json(out, have); print('done gen', split, flush=True)


@torch.no_grad()
def parse_pool(parser_dir, model, split, batch=256):
    caps = json.load(open(RS/f'captions_{model}_{split}.json'))
    reqs = requests(split, {'test': 64, 'validation': 256}[split])
    name = f'{model}_freetext'; out, sf = RS/f'llm_plans_{name}_{split}.npz', RS/f'llm_plans_{name}_{split}_stats.json'
    tok, m = load(parser_dir)
    have = {k: list(v) for k, v in np.load(out).items()} if out.exists() else {}
    stats = json.load(open(sf)) if sf.exists() else {'calls': 0, 'rejected': 0, 'lock_violations': 0, 'requested_values': 0}
    done_n = {k: stats.get(f'n|{k}', 0) for k in reqs}  # captions consumed per request (accepted or rejected)
    jobs = [(k, i) for k in reqs for i in range(done_n[k], len(caps.get(k, [])))]
    t0 = time.time()
    for s in range(0, len(jobs), batch):
        chunk = jobs[s:s+batch]
        enc = tok([tok.apply_chat_template([{'role': 'system', 'content': PARSE_SYS}, {'role': 'user', 'content': parse_text(caps[k][i])}],
                                           tokenize=False, add_generation_prompt=True) for k, i in chunk],
                  return_tensors='pt', padding=True).to('cuda')
        g = m.generate(**enc, do_sample=False, max_new_tokens=24*len(ATTRS), pad_token_id=tok.pad_token_id)
        for (k, i), t in zip(chunk, tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
            stats['calls'] += 1; stats[f'n|{k}'] = i+1
            r = parse(t)
            if r is None:
                stats['rejected'] += 1; continue
            ev = reqs[k][0]
            stats['requested_values'] += len(ev); stats['lock_violations'] += sum(r[j] != v for j, v in ev.items())
            for j, v in ev.items():
                r[j] = v
            have.setdefault(k, []).append(r)
        if (s//batch) % 10 == 0:
            save(out, have, sf, stats); print(f'{time.time()-t0:.0f}s parsed {s+len(chunk)}/{len(jobs)} rejected {stats["rejected"]}', flush=True)
    save(out, have, sf, stats); print('done parse', split, {k: v for k, v in stats.items() if '|' not in k}, flush=True)


def parse_api(api_model, model, split, workers=48):
    """Parser through a user-configured endpoint (temperature 0); same bookkeeping as parse_pool."""
    from concurrent.futures import ThreadPoolExecutor
    import urllib.request
    from api_plan import api_config
    conf = api_config()
    caps = json.load(open(RS/f'captions_{model}_{split}.json'))
    reqs = requests(split, {'test': 64, 'validation': 256}[split])
    name = f'{model}_freetext'; out, sf = RS/f'llm_plans_{name}_{split}.npz', RS/f'llm_plans_{name}_{split}_stats.json'
    have = {k: list(v) for k, v in np.load(out).items()} if out.exists() else {}
    stats = json.load(open(sf)) if sf.exists() else {'calls': 0, 'rejected': 0, 'lock_violations': 0, 'requested_values': 0,
                                                     'transport_failures': 0, 'parser': api_model}

    def call(c):
        body = {'model': api_model, 'temperature': 0, 'max_tokens': 2048,
                'messages': [{'role': 'system', 'content': PARSE_SYS}, {'role': 'user', 'content': parse_text(c)}]}
        req = urllib.request.Request(conf['baseUrl'].rstrip('/')+'/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer '+conf['apiKey'], 'Content-Type': 'application/json'})
        for a in range(6):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r)['choices'][0]['message']['content'] or ''
            except Exception:
                time.sleep(2*(a+1))
        return None
    t0 = time.time()
    for k in reqs:
        start = stats.get(f'n|{k}', 0); todo = caps.get(k, [])[start:]
        if not todo:
            continue
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(call, todo))
        ev = reqs[k][0]
        for t in res:
            if t is None:
                stats['transport_failures'] += 1; continue
            stats['calls'] += 1
            r = parse(t)
            if r is None:
                stats['rejected'] += 1; continue
            stats['requested_values'] += len(ev); stats['lock_violations'] += sum(r[j] != v for j, v in ev.items())
            for j, v in ev.items():
                r[j] = v
            have.setdefault(k, []).append(r)
        stats[f'n|{k}'] = start+len(todo)
        save(out, have, sf, stats)
        print(f'{time.time()-t0:.0f}s {k} {len(have.get(k, []))}', flush=True)
    print('done parse', split, {k: v for k, v in stats.items() if '|' not in k}, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'gen':
        gen(a[1], a[2], int(a[3]), int(a[4]))
    elif a[0] == 'parse_api':
        parse_api(a[1], a[2], a[3])
    else:
        parse_pool(a[1], a[2], a[3])
