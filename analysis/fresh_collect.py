"""Collect independent scoring samples for the two locally available planners.

The classifiers are fixed functions of original planner_counts.json.gz. Do not use
these observations to tune them. For each parent, keep the first 16 valid replies.
Use a different torch seed for every batch, with a range disjoint from all old
32-bit seeds and indexed by model and domain. No requests go to external APIs.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from channel import save
from paired import DOMAINS, LLMS, protocol

BASE=Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0,str(BASE/'v2'))
M=16
MODELS=LLMS[:2]
CAPACITY=(64,12)
PREFIX=0x6D514A0296000000


def persist(path,payload):
    data=(json.dumps(payload,allow_nan=False,sort_keys=True)+'\n').encode()
    for attempt in range(60):
        try:
            save(path,data)
            return
        except OSError as exc:
            if exc.errno!=28 or attempt==59:raise
            time.sleep(1)


def batch_seed(domain,model,step):
    # This maps all (model, domain, batch) triples injectively. Different
    # rows draw from separate positions of the batched sampling stream.
    assert 0<=step<65536
    return PREFIX+(MODELS.index(model)*4+DOMAINS.index(domain))*65536+step


@torch.inference_mode()
def collect(root,out,name,split=False,first_part=False):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import core,llm_plan
    if first_part and (not split or name!=MODELS[1]):
        raise ValueError('--first-part uses the two-device Llama configuration')
    t0=time.monotonic()
    cap=CAPACITY[MODELS.index(name)]
    folder=root/'models'/name
    placement=None
    if split:
        assert name=='llama3.1-8b' and torch.cuda.device_count()==2
        placement={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':1,'lm_head':1}
        placement.update({f'model.layers.{j}':int(j>=16) for j in range(32)})
    model=AutoModelForCausalLM.from_pretrained(str(folder),dtype=torch.bfloat16,
                                             device_map=placement,local_files_only=True).eval()
    if not split:
        model.cuda()
    tok=AutoTokenizer.from_pretrained(str(folder),padding_side='left',local_files_only=True)
    tok.pad_token=tok.pad_token or tok.eos_token
    for d in DOMAINS:
        path=out/f'{d}_{name}.json'
        os.environ['V2_DOMAIN']=d
        importlib.reload(core)
        importlib.reload(llm_plan)
        edges,_,keep,_=protocol(BASE/'protocol'/d)
        assert core.DOMAIN==d and core.ATTRS==json.loads((BASE/'protocol'/d/'attrs_selected.json').read_text())
        req={str(e['id']):{int(i):v for i,v in e['coarse'].items()} for e in edges if keep[e['id']]}
        names=list(req)
        prompts={}
        for idx,s in req.items():
            x=np.zeros(len(core.ATTRS),int)
            mask=np.zeros(len(x),bool)
            for j,v in s.items():
                mask[j]=True
                x[j]=v
            prompts[idx]=llm_plan.chat_text(tok,core.prompt(x,mask),'population',{})
        meta=dict(domain=d,model=name,n=M,seed0=batch_seed(d,name,0),capacity=cap,ids=names)
        state=dict(meta=meta,calls=0,rejected=0,step=0,rows={idx:[] for idx in names})
        if path.exists():
            state=json.loads(path.read_text())
            assert state['meta']==meta
        # Preserve the original first twelve Llama batches and then use
        # the recorded larger batch size. The number accepted stays fixed.
        schedule=[12,12,48] if name==MODELS[1] and d==DOMAINS[0] else [0,cap,48 if name==MODELS[1] else cap]
        assert state.get('batch_plan',schedule)==schedule
        state['batch_plan']=schedule
        start=time.monotonic()
        while True:
            if first_part and d=='cub' and state['step']>=12:
                print('Switch point after CUB batch 12. Resume on one device.')
                return
            # Fill each batch cyclically, with replacement only in subsequent rounds.
            remaining=[i for i in names if len(state['rows'][i])<M]
            if not remaining:break
            limit=schedule[1] if state['step']<schedule[0] else schedule[2]
            slots=[i for t in range(M) for i in remaining if len(state['rows'][i])+t<M][:limit]
            torch.manual_seed(batch_seed(d,name,state['step']))
            enc=tok([prompts[i] for i in slots],padding=True,return_tensors='pt').to('cuda')
            seq=model.generate(**enc,do_sample=True,temperature=1.,top_p=1.,top_k=0,
                     max_new_tokens=24*len(core.ATTRS),pad_token_id=tok.pad_token_id)
            seq=tok.batch_decode(seq[:,enc['input_ids'].shape[1]:],skip_special_tokens=True)
            assert len(slots)==len(seq)
            for i,g in zip(slots,seq):
                state['calls']+=1
                x=llm_plan.parse(g)
                if x is None:
                    state['rejected']+=1
                    continue
                for j,v in req[i].items(): x[j]=v
                assert len(state['rows'][i])<M
                state['rows'][i].append(x)
            state['step']+=1
            if state['step']>10*M*len(names):raise RuntimeError('Unable to fill every request')
            n=sum(map(len,state['rows'].values()))
            assert state['calls']==n+state['rejected']
            if state['step']%4==0 or n==M*len(names) or state['step']==1:
                persist(path,state)
                print(name,d,state['step'],n,'of',M*len(names),'rejected',state['rejected'],
                      'elapsed',round(time.monotonic()-start,1),'s',flush=True)
    print('Finished collection',name,round(time.monotonic()-t0,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--split',action='store_true',help='Place Llama layers 0-15 and 16-31 on separate GPUs')
    p.add_argument('--first-part',action='store_true',help='Stop at the original two-device switch point')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    os.environ['MQJ_ROOT']=str(args.root.resolve())
    collect(args.root.resolve(),args.out,args.model,args.split,args.first_part)
