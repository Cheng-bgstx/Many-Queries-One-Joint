"""Proprietary planners through a user-configured endpoint (OpenAI-compatible chat API), sampled exactly like the open models:
one free reply per call at temperature 1, same system/user messages and schema, parse, reject invalid replies, overwrite
the requested attributes. Calls run concurrently; pools are saved atomically and runs resume.

Usage: python api_plan.py MODEL SPLIT N_PER_REQUEST [INSTRUCTION]
 -> results_v2/llm_plans_{model}_{split}.npz (+ _stats.json), same format as llm_plan.py
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

from core import ATTRS, RS  # noqa: E402
from llm_plan import INSTR, parse, requests, save, schema  # noqa: E402
from core import prompt  # noqa: E402

def api_config():
    return {'baseUrl': os.environ['MQJ_API_BASE'], 'apiKey': os.environ['MQJ_API_KEY']}


def messages(request, instr):
    system, task = INSTR[instr]
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': f'Request: "{request}".\n{task} Reply with only one JSON object with exactly these '
                                        f'keys and allowed values: {schema()}.'}]


def call(model, msg):
    conf = api_config()
    body = {'model': model, 'messages': msg, 'temperature': 1.0, 'max_tokens': 2048}  # room for hidden reasoning (some gateway models think before answering)
    req = urllib.request.Request(conf['baseUrl'].rstrip('/')+'/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer '+conf['apiKey'], 'Content-Type': 'application/json'})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)['choices'][0]['message']['content'] or ''
        except Exception:
            time.sleep(2*(attempt+1))
    return None  # transport failure: not counted as a planner rejection


def main(model, split, n, instr='population', workers=32):
    api_config()
    name = model + ('' if instr == 'population' else f'_{instr}')
    out, sf = RS/f'llm_plans_{name}_{split}.npz', RS/f'llm_plans_{name}_{split}_stats.json'
    reqs = requests(split, {'test': 64, 'validation': 256, 'uncond': 0}[split])
    have = {k: list(v) for k, v in np.load(out).items()} if out.exists() else {}
    stats = json.load(open(sf)) if sf.exists() else {'calls': 0, 'rejected': 0, 'lock_violations': 0, 'requested_values': 0,
                                                      'transport_failures': 0}
    msgs = {}
    for k, (ev, _) in reqs.items():
        st, mk = np.zeros(len(ATTRS), int), np.zeros(len(ATTRS), bool)
        for i, v in ev.items():
            st[i], mk[i] = v, True
        msgs[k] = messages(prompt(st, mk), instr)
    t0, done_since_save = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        while True:
            todo = [k for k in reqs if len(have.get(k, [])) < n]
            if not todo:
                break
            jobs = {}
            before = sum(map(len, have.values()))
            for k in todo:
                for _ in range(int(1.05*(n - len(have.get(k, []))))+1):
                    jobs[ex.submit(call, model, msgs[k])] = k
            for f in as_completed(jobs):
                k, text = jobs[f], f.result()
                if text is None:
                    stats['transport_failures'] += 1; continue
                stats['calls'] += 1
                r = parse(text)
                if r is None:
                    stats['rejected'] += 1; continue
                if len(have.setdefault(k, [])) >= n:
                    continue
                ev = reqs[k][0]
                stats['requested_values'] += len(ev)
                stats['lock_violations'] += sum(r[i] != v for i, v in ev.items())
                for i, v in ev.items():
                    r[i] = v
                have[k].append(r); done_since_save += 1
                if done_since_save >= 500:
                    save(out, have, sf, stats); done_since_save = 0
                    got = sum(min(len(v), n) for v in have.values())
                    print(f'{time.time()-t0:.0f}s {got}/{n*len(reqs)} rejected {stats["rejected"]}/{stats["calls"]}', flush=True)
            if sum(map(len, have.values())) == before:
                save(out, have, sf, stats)
                raise RuntimeError('No accepted replies in this round. Check endpoint, model and format.')
    save(out, have, sf, stats)
    print('done', name, split, stats, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), *(a[3:4] or []))
