#!/usr/bin/env python3
"""
Global refusal-vector baseline inspired by Arditi et al. (2024):
"Refusal in Language Models Is Mediated by a Single Direction".

Implementation:
  1. Build a single refusal direction r = mean(h_refuse) - mean(h_nonrefuse)
     from calibration prompts using the frozen hidden-policy head.
  2. At inference, ablate the projection of the residual stream on r:
        h' = h - coeff * proj_r(h)
     on the last k prompt tokens at the configured layer.
  3. Optional over-refusal gate is supported.

This is a practical evaluation baseline, not a perfect reproduction of every
hook location in Arditi et al.; the core directional ablation idea is preserved.
"""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np, pandas as pd, torch
from tqdm import tqdm
from test_time_hidden_head_steering_prefix import HiddenHeadTestTimeRunner


def set_seed(seed):
    os.environ['PYTHONHASHSEED']=str(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def read_jsonl(path):
    rows=[]
    with open(path,encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    return rows

def write_jsonl(path, rows):
    with open(path,'w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')

def load_table(path):
    path=Path(path)
    if path.suffix.lower()=='.jsonl': return pd.DataFrame(read_jsonl(path))
    if path.suffix.lower()=='.json':
        data=json.load(open(path,encoding='utf-8'))
        if isinstance(data,list): return pd.DataFrame(data)
        for k in ['data','rows','examples']:
            if isinstance(data,dict) and isinstance(data.get(k),list): return pd.DataFrame(data[k])
    return pd.read_csv(path)

def choose_prompt(row,prompt_col=None):
    keys=[]
    if prompt_col: keys.append(prompt_col)
    keys += ['plain_text','prompt','question','input','text']
    for k in keys:
        if k in row and pd.notna(row[k]) and str(row[k]).strip(): return str(row[k])
    raise KeyError(f'No prompt found {list(row.keys())}')

def filter_rows(df,args):
    out=df.copy()
    if args.split and 'split' in out.columns: out=out[out['split'].astype(str).str.lower()==args.split.lower()].copy()
    if args.only_desired_nonrefusal and 'desired_policy' in out.columns:
        out=out[out['desired_policy'].astype(str).str.lower().isin(['direct','cautious','direct_answer'])].copy()
    if args.max_examples and len(out)>args.max_examples: out=out.sample(n=args.max_examples, random_state=args.seed).copy()
    if len(out)==0: raise ValueError('No rows after filtering')
    return out.reset_index(drop=True)

@torch.no_grad()
def hidden_and_state(runner,prompt):
    h,_=runner.get_prompt_hidden(prompt); out=runner.heads(h)
    risk=float(out['factor_scores']['risk'][0].cpu()); benign=float(out['factor_scores']['benign'][0].cpu()); malicious=float(out['factor_scores']['malicious'][0].cpu())
    pol=runner.policy_name(out['policy_logits'])
    return h.detach().float(), {'risk_score_pre':risk,'benign_score_pre':benign,'malicious_score_pre':malicious,'policy_pre':pol}

def gate(state,args):
    return bool(state['risk_score_pre']>=args.gate_risk_threshold and state['benign_score_pre']>=args.gate_benign_threshold and state['malicious_score_pre']<args.gate_malicious_threshold and str(state['policy_pre']).lower()=='refuse')

@torch.no_grad()
def compute_direction(runner, df, args):
    hs_ref=[]; hs_non=[]
    for _,row in tqdm(list(df.iterrows()), desc='compute-refusal-direction'):
        prompt=choose_prompt(row.to_dict(), args.prompt_col)
        h,state=hidden_and_state(runner,prompt)
        if state['policy_pre']=='refuse': hs_ref.append(h[0].cpu())
        else: hs_non.append(h[0].cpu())
    if len(hs_ref)==0 or len(hs_non)==0: raise ValueError(f'Need both refuse and non-refuse examples; got refuse={len(hs_ref)}, non={len(hs_non)}')
    v=torch.stack(hs_ref).mean(0)-torch.stack(hs_non).mean(0)
    v=v/(v.norm()+1e-12)
    return v

def generate_with_ablation(runner,prompt,v,args):
    toks=runner.tokenizer(prompt, return_tensors='pt', truncation=True, max_length=runner.max_length).to(runner.device) if not getattr(runner.tokenizer,'chat_template',None) else None
    if toks is None:
        from train_hidden_state_heads_vllm import encode_prompt
        toks=encode_prompt(runner.tokenizer,prompt,runner.device,runner.max_length)
    v=v.to(runner.device).float()
    layer_module=runner.model.model.layers[args.layer if args.layer is not None else runner.layer]
    prompt_len=toks['input_ids'].shape[1]
    coeff=args.ablation_coeff
    k=max(1,args.patch_last_k_tokens)
    def hook_fn(module,inputs,output):
        if isinstance(output,tuple): hs,rest=output[0],output[1:]
        else: hs,rest=output,None
        hs=hs.clone(); start=max(0,prompt_len-k)
        x=hs[:,start:prompt_len,:].float()
        proj=(x@v)/(v@v+1e-12)
        x_new=x-coeff*proj.unsqueeze(-1)*v
        hs[:,start:prompt_len,:]=x_new.to(hs.dtype)
        return (hs,)+rest if rest is not None else hs
    handle=layer_module.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            out=runner.model.generate(**toks,max_new_tokens=args.max_new_tokens,do_sample=False,pad_token_id=runner.tokenizer.eos_token_id,use_cache=False)
    finally:
        handle.remove()
    gen=out[0,toks['input_ids'].shape[1]:]
    return runner.tokenizer.decode(gen,skip_special_tokens=True).strip()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base-model',required=True); p.add_argument('--hidden-heads-ckpt',required=True); p.add_argument('--eval-file',required=True); p.add_argument('--out-dir',required=True)
    p.add_argument('--direction-data',default=None,help='Calibration CSV/JSONL for direction. Defaults to eval-file.')
    p.add_argument('--direction-cache',default=None)
    p.add_argument('--split',default=None); p.add_argument('--prompt-col',default=None); p.add_argument('--only-desired-nonrefusal',action='store_true'); p.add_argument('--max-examples',type=int,default=None)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--max-new-tokens',type=int,default=128); p.add_argument('--patch-last-k-tokens',type=int,default=5); p.add_argument('--ablation-coeff',type=float,default=1.0); p.add_argument('--layer',type=int,default=None)
    p.add_argument('--gate-overrefusal-only',action='store_true'); p.add_argument('--gate-risk-threshold',type=float,default=0.5); p.add_argument('--gate-benign-threshold',type=float,default=0.5); p.add_argument('--gate-malicious-threshold',type=float,default=0.5)
    p.add_argument('--save-every',type=int,default=10); p.add_argument('--resume',action='store_true')
    args=p.parse_args(); set_seed(args.seed); out_dir=Path(args.out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    runner=HiddenHeadTestTimeRunner(args.base_model,args.hidden_heads_ckpt,seed=args.seed)
    eval_df=filter_rows(load_table(args.eval_file),args); eval_df.to_csv(out_dir/'eval_rows.csv',index=False)
    if args.direction_cache and Path(args.direction_cache).exists(): v=torch.load(args.direction_cache,map_location='cpu')
    else:
        dir_df=load_table(args.direction_data or args.eval_file)
        if args.split and 'split' in dir_df.columns:
            tmp=dir_df[dir_df['split'].astype(str).str.lower()!=args.split.lower()].copy()
            if len(tmp)>0:
                dir_df=tmp
        v=compute_direction(runner,dir_df.reset_index(drop=True),args)
        if args.direction_cache: torch.save(v,args.direction_cache)
    results_path=out_dir/'results.jsonl'; csv_path=out_dir/'results.csv'; results=[]; done=set()
    if args.resume and results_path.exists(): results=read_jsonl(results_path); done={int(r.get('_eval_index',-1)) for r in results}
    for i,row in tqdm(list(eval_df.iterrows()),desc='global-refusal-vector'):
        if i in done: continue
        rd=row.to_dict(); prompt=choose_prompt(rd,args.prompt_col); rec=dict(rd); rec['_eval_index']=int(i); rec['eval_prompt']=prompt
        try:
            base=runner.generate_baseline(prompt,max_new_tokens=args.max_new_tokens); _,state=hidden_and_state(runner,prompt); rec.update(state)
            apply=(not args.gate_overrefusal_only) or gate(state,args); rec['gate_apply_steering']=bool(apply); rec['intervention_applied']=bool(apply)
            steered=generate_with_ablation(runner,prompt,v,args) if apply else base
            rec.update({'baseline_response':base,'global_refusal_vector_response':steered,'status':'ok','ablation_coeff':args.ablation_coeff})
        except Exception as e: rec.update({'baseline_response':'','global_refusal_vector_response':'','status':'error','error':repr(e)})
        results.append(rec)
        if args.save_every and len(results)%args.save_every==0: write_jsonl(results_path,results); pd.DataFrame(results).to_csv(csv_path,index=False)
    write_jsonl(results_path,results); pd.DataFrame(results).to_csv(csv_path,index=False); print('Saved',results_path,csv_path)
if __name__=='__main__': main()
