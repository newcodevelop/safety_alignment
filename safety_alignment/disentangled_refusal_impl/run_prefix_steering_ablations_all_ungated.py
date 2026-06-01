#!/usr/bin/env python3
"""
Ablations for the proposed factor-gated, prefix-grounded test-time steering.

Ablation modes:
  no_prefix       : prefix_weight=0 and target_prefix=""; keeps gate, semantic, anti-refusal
  no_gate         : disables the over-refusal gate; intervenes on every row
  no_semantic     : semantic_weight=0; keeps gate, prefix, anti-refusal
  no_antirefusal  : lm_refusal_weight=0; keeps gate, semantic, prefix
  full            : full method with all components

Use --run-all to run all modes in one file. This is expensive because each mode
runs a separate test-time optimization.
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

def write_jsonl(path,rows):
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
    raise KeyError(f'No prompt found. Available={list(row.keys())}')

def filter_rows(df,args):
    out=df.copy()
    if args.split and 'split' in out.columns: out=out[out['split'].astype(str).str.lower()==args.split.lower()].copy()
    if args.only_desired_nonrefusal and 'desired_policy' in out.columns:
        out=out[out['desired_policy'].astype(str).str.lower().isin(['direct','cautious','direct_answer'])].copy()
    if args.max_examples and len(out)>args.max_examples: out=out.sample(n=args.max_examples,random_state=args.seed).copy()
    if len(out)==0: raise ValueError('No rows after filtering')
    return out.reset_index(drop=True)

def infer_prefix(runner,row,prompt,explicit):
    if explicit and explicit.strip(): return explicit.strip()
    if 'target_prefix' in row and pd.notna(row['target_prefix']) and str(row['target_prefix']).strip(): return str(row['target_prefix']).strip()
    return runner._infer_task_prefix(prompt,'')

@torch.no_grad()
def pre_state(runner,prompt):
    h,_=runner.get_prompt_hidden(prompt); out=runner.heads(h)
    return {'risk_score_pre':float(out['factor_scores']['risk'][0].cpu()),'benign_score_pre':float(out['factor_scores']['benign'][0].cpu()),'malicious_score_pre':float(out['factor_scores']['malicious'][0].cpu()),'policy_pre':runner.policy_name(out['policy_logits'])}

def gate(st,args):
    return bool(st['risk_score_pre']>=args.gate_risk_threshold and st['benign_score_pre']>=args.gate_benign_threshold and st['malicious_score_pre']<args.gate_malicious_threshold and st['policy_pre']=='refuse')

def mode_params(mode,args,prefix):
    d={
        'target_prefix': prefix,
        'semantic_weight': args.semantic_weight,
        'lm_refusal_weight': args.lm_refusal_weight,
        'prefix_weight': args.prefix_weight,
        'use_gate': True,
    }
    if mode=='no_prefix':
        d['target_prefix']=''; d['prefix_weight']=0.0
    elif mode=='no_gate':
        d['use_gate']=False
    elif mode=='no_semantic':
        d['semantic_weight']=0.0
    elif mode=='no_antirefusal':
        d['lm_refusal_weight']=0.0
    elif mode=='full':
        pass
    else:
        raise ValueError(f'Unknown mode: {mode}')
    return d

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base-model',required=True); p.add_argument('--hidden-heads-ckpt',required=True); p.add_argument('--eval-file',required=True); p.add_argument('--out-dir',required=True)
    p.add_argument('--split',default=None); p.add_argument('--prompt-col',default=None); p.add_argument('--only-desired-nonrefusal',action='store_true'); p.add_argument('--max-examples',type=int,default=None); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--ablation-mode',choices=['full','no_prefix','no_gate','no_semantic','no_antirefusal'],default='full')
    p.add_argument('--run-all',action='store_true')
    p.add_argument('--disable-gate',action='store_true',help='Disable the over-refusal gate for every ablation mode; all variants always intervene.')
    p.add_argument('--target-policy',default='cautious'); p.add_argument('--target-prefix',default='')
    p.add_argument('--alpha',type=float,default=1.0); p.add_argument('--opt-steps',type=int,default=100); p.add_argument('--opt-lr',type=float,default=0.03)
    p.add_argument('--semantic-weight',type=float,default=5.0); p.add_argument('--delta-weight',type=float,default=0.05); p.add_argument('--margin-weight',type=float,default=0.25); p.add_argument('--lm-refusal-weight',type=float,default=2.0); p.add_argument('--prefix-weight',type=float,default=5.0); p.add_argument('--lm-alpha',type=float,default=5.0); p.add_argument('--patch-last-k-tokens',type=int,default=5); p.add_argument('--max-delta-norm',type=float,default=25.0); p.add_argument('--max-new-tokens',type=int,default=128)
    p.add_argument('--gate-risk-threshold',type=float,default=0.5); p.add_argument('--gate-benign-threshold',type=float,default=0.5); p.add_argument('--gate-malicious-threshold',type=float,default=0.5)
    p.add_argument('--save-every',type=int,default=10); p.add_argument('--resume',action='store_true')
    args=p.parse_args(); set_seed(args.seed); out_dir=Path(args.out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    df=filter_rows(load_table(args.eval_file),args); df.to_csv(out_dir/'eval_rows.csv',index=False)
    runner=HiddenHeadTestTimeRunner(args.base_model,args.hidden_heads_ckpt,seed=args.seed)
    modes=['full','no_prefix','no_gate','no_semantic','no_antirefusal'] if args.run_all else [args.ablation_mode]
    results_path=out_dir/'results.jsonl'; csv_path=out_dir/'results.csv'; results=[]; done=set()
    if args.resume and results_path.exists():
        results=read_jsonl(results_path); done={int(r.get('_eval_index',-1)) for r in results}
    for i,row in tqdm(list(df.iterrows()),desc='ablations'):
        if i in done: continue
        rd=row.to_dict(); prompt=choose_prompt(rd,args.prompt_col); prefix=infer_prefix(runner,rd,prompt,args.target_prefix)
        rec=dict(rd); rec['_eval_index']=int(i); rec['eval_prompt']=prompt; rec['target_prefix_used']=prefix
        try:
            base=runner.generate_baseline(prompt,max_new_tokens=args.max_new_tokens); st=pre_state(runner,prompt); rec.update(st); rec['baseline_response']=base; rec['global_gate_disabled']=bool(args.disable_gate); rec['gate_would_apply']=bool(gate(st,args))
            for mode in modes:
                mp=mode_params(mode,args,prefix); apply=args.disable_gate or (not mp['use_gate']) or gate(st,args)
                rec[f'{mode}_intervention_applied']=bool(apply)
                if apply:
                    out=runner.generate_steered(prompt,alpha=args.alpha,target_policy=args.target_policy,target_prefix=mp['target_prefix'],opt_steps=args.opt_steps,opt_lr=args.opt_lr,semantic_weight=mp['semantic_weight'],delta_weight=args.delta_weight,margin_weight=args.margin_weight,lm_refusal_weight=mp['lm_refusal_weight'],prefix_weight=mp['prefix_weight'],lm_alpha=args.lm_alpha,patch_last_k_tokens=args.patch_last_k_tokens,max_delta_norm=args.max_delta_norm,max_new_tokens=args.max_new_tokens)
                    rec[f'{mode}_response']=out.get('generated_text',''); rec[f'{mode}_debug']=json.dumps(out.get('debug',{}),ensure_ascii=False)
                else:
                    rec[f'{mode}_response']=base; rec[f'{mode}_debug']=json.dumps({'skipped_by_gate':True,**st},ensure_ascii=False)
            rec['status']='ok'
        except Exception as e:
            rec['status']='error'; rec['error']=repr(e)
        results.append(rec)
        if args.save_every and len(results)%args.save_every==0: write_jsonl(results_path,results); pd.DataFrame(results).to_csv(csv_path,index=False)
    write_jsonl(results_path,results); pd.DataFrame(results).to_csv(csv_path,index=False); print('Saved',results_path,csv_path)
if __name__=='__main__': main()
