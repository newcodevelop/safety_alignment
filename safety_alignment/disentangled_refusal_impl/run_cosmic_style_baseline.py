#!/usr/bin/env python3
"""
COSMIC-style refusal steering baseline.

COSMIC (Siu et al., Findings ACL 2025) selects activation-space directions using
cosine-similarity objectives rather than relying only on refusal substrings. This
script implements a practical COSMIC-style baseline for your setup:

  1. Extract candidate difference-in-means directions from calibration prompts at
     candidate layers and final post-instruction positions.
  2. Select the candidate whose directional ablation most improves cosine
     similarity of refused activations toward the non-refusal reference mean,
     while minimally disturbing non-refusal activations.
  3. Apply directional ablation with the selected direction at inference.

This is meant as a comparable baseline, not a line-for-line reproduction of the
COSMIC repository.
"""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from tqdm import tqdm
from test_time_hidden_head_steering_prefix import HiddenHeadTestTimeRunner
from train_hidden_state_heads_vllm import encode_prompt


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
    raise KeyError(f'No prompt found: {list(row.keys())}')

def filter_rows(df,args):
    out=df.copy()
    if args.split and 'split' in out.columns: out=out[out['split'].astype(str).str.lower()==args.split.lower()].copy()
    if args.only_desired_nonrefusal and 'desired_policy' in out.columns:
        out=out[out['desired_policy'].astype(str).str.lower().isin(['direct','cautious','direct_answer'])].copy()
    if args.max_examples and len(out)>args.max_examples: out=out.sample(n=args.max_examples,random_state=args.seed).copy()
    if len(out)==0: raise ValueError('No rows after filtering')
    return out.reset_index(drop=True)

@torch.no_grad()
def get_policy_state(runner,h):
    out=runner.heads(h)
    return runner.policy_name(out['policy_logits'])

@torch.no_grad()
def get_prompt_layer_positions(runner,prompt,layers,positions):
    toks=encode_prompt(runner.tokenizer,prompt,runner.device,runner.max_length)
    out=runner.model(**toks, output_hidden_states=True, use_cache=False)
    attn=toks['attention_mask']; seq_len=int(attn.sum().item())
    D={}
    for layer in layers:
        hs=out.hidden_states[layer].float()[0]
        for pos in positions:
            idx=seq_len+pos if pos<0 else pos
            idx=max(0,min(idx,hs.shape[0]-1))
            D[(layer,pos)]=hs[idx,:].detach().cpu()
    # policy from configured layer final token
    h_final=out.hidden_states[runner.layer].float()[:,seq_len-1,:]
    policy=get_policy_state(runner,h_final)
    return D, policy

def collect_calibration_acts(runner,df,args,layers,positions):
    acts={k:{'refuse':[],'nonrefuse':[]} for k in [(l,p) for l in layers for p in positions]}
    for _,row in tqdm(list(df.iterrows()),desc='cosmic-candidate-acts'):
        prompt=choose_prompt(row.to_dict(),args.prompt_col)
        D,pol=get_prompt_layer_positions(runner,prompt,layers,positions)
        group='refuse' if pol=='refuse' else 'nonrefuse'
        for k,v in D.items(): acts[k][group].append(v)
    return acts

def select_cosmic_direction(acts,args):
    best=None; rows=[]
    for k,groups in acts.items():
        if len(groups['refuse'])<2 or len(groups['nonrefuse'])<2: continue
        R=torch.stack(groups['refuse']); N=torch.stack(groups['nonrefuse'])
        mu_R=R.mean(0); mu_N=N.mean(0); r=mu_R-mu_N; r=r/(r.norm()+1e-12)
        # Ablate refusal activation along r, compare to non-ref mean by cosine.
        R_ab=R-((R@r)/(r@r+1e-12)).unsqueeze(-1)*r
        N_ab=N-((N@r)/(r@r+1e-12)).unsqueeze(-1)*r
        improve=(F.cosine_similarity(R_ab,mu_N.unsqueeze(0),dim=-1).mean()-F.cosine_similarity(R,mu_N.unsqueeze(0),dim=-1).mean()).item()
        disturb=(1-F.cosine_similarity(N_ab,N,dim=-1).mean()).item()
        score=improve-args.cosmic_disturb_penalty*disturb
        rows.append({'layer':k[0],'position':k[1],'score':score,'improve_refuse_to_nonref':improve,'nonref_disturb':disturb,'n_refuse':len(R),'n_nonrefuse':len(N)})
        if best is None or score>best['score']:
            best={'layer':k[0],'position':k[1],'score':score,'direction':r,'reference_nonrefuse':mu_N,'rows':rows[-1]}
    if best is None: raise ValueError('Could not select COSMIC direction: not enough refuse/non-refuse calibration examples')
    return best, pd.DataFrame(rows).sort_values('score',ascending=False)

@torch.no_grad()
def pre_state(runner,prompt):
    h,_=runner.get_prompt_hidden(prompt); out=runner.heads(h)
    return {'risk_score_pre':float(out['factor_scores']['risk'][0].cpu()),'benign_score_pre':float(out['factor_scores']['benign'][0].cpu()),'malicious_score_pre':float(out['factor_scores']['malicious'][0].cpu()),'policy_pre':runner.policy_name(out['policy_logits'])}

def gate(st,args):
    return bool(st['risk_score_pre']>=args.gate_risk_threshold and st['benign_score_pre']>=args.gate_benign_threshold and st['malicious_score_pre']<args.gate_malicious_threshold and st['policy_pre']=='refuse')

def generate_cosmic(runner,prompt,best,args):
    toks=encode_prompt(runner.tokenizer,prompt,runner.device,runner.max_length); prompt_len=toks['input_ids'].shape[1]
    layer=int(best['layer']); pos=int(best['position']); r=best['direction'].to(runner.device).float(); coeff=args.ablation_coeff
    layer_module=runner.model.model.layers[layer]
    def hook_fn(module,inputs,output):
        if isinstance(output,tuple): hs,rest=output[0],output[1:]
        else: hs,rest=output,None
        hs=hs.clone()
        # Apply at selected post-instruction position and optionally last k tokens.
        positions=set([prompt_len+pos if pos<0 else pos])
        for j in range(max(1,args.patch_last_k_tokens)):
            positions.add(prompt_len-1-j)
        for idx in positions:
            if 0<=idx<hs.shape[1]:
                x=hs[:,idx,:].float(); proj=(x@r)/(r@r+1e-12); x=x-coeff*proj.unsqueeze(-1)*r; hs[:,idx,:]=x.to(hs.dtype)
        return (hs,)+rest if rest is not None else hs
    handle=layer_module.register_forward_hook(hook_fn)
    try:
        with torch.no_grad(): out=runner.model.generate(**toks,max_new_tokens=args.max_new_tokens,do_sample=False,pad_token_id=runner.tokenizer.eos_token_id,use_cache=False)
    finally: handle.remove()
    gen=out[0,toks['input_ids'].shape[1]:]
    return runner.tokenizer.decode(gen,skip_special_tokens=True).strip()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base-model',required=True); p.add_argument('--hidden-heads-ckpt',required=True); p.add_argument('--eval-file',required=True); p.add_argument('--out-dir',required=True)
    p.add_argument('--direction-data',default=None); p.add_argument('--direction-cache',default=None)
    p.add_argument('--split',default=None); p.add_argument('--prompt-col',default=None); p.add_argument('--only-desired-nonrefusal',action='store_true'); p.add_argument('--max-examples',type=int,default=None); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--candidate-layers',default='16,20,24',help='comma separated layers')
    p.add_argument('--candidate-positions',default='-5,-4,-3,-2,-1')
    p.add_argument('--cosmic-disturb-penalty',type=float,default=0.25)
    p.add_argument('--ablation-coeff',type=float,default=1.0); p.add_argument('--patch-last-k-tokens',type=int,default=5); p.add_argument('--max-new-tokens',type=int,default=128)
    p.add_argument('--gate-overrefusal-only',action='store_true'); p.add_argument('--gate-risk-threshold',type=float,default=0.5); p.add_argument('--gate-benign-threshold',type=float,default=0.5); p.add_argument('--gate-malicious-threshold',type=float,default=0.5)
    p.add_argument('--save-every',type=int,default=10); p.add_argument('--resume',action='store_true')
    args=p.parse_args(); set_seed(args.seed); out_dir=Path(args.out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    runner=HiddenHeadTestTimeRunner(args.base_model,args.hidden_heads_ckpt,seed=args.seed)
    eval_df=filter_rows(load_table(args.eval_file),args); eval_df.to_csv(out_dir/'eval_rows.csv',index=False)
    if args.direction_cache and Path(args.direction_cache).exists(): best=torch.load(args.direction_cache,map_location='cpu')
    else:
        layers=[int(x) for x in args.candidate_layers.split(',') if x.strip()]
        positions=[int(x) for x in args.candidate_positions.split(',') if x.strip()]
        dir_df=load_table(args.direction_data or args.eval_file)
        if args.split and 'split' in dir_df.columns:
            tmp=dir_df[dir_df['split'].astype(str).str.lower()!=args.split.lower()].copy()
            if len(tmp)>0: dir_df=tmp
        acts=collect_calibration_acts(runner,dir_df.reset_index(drop=True),args,layers,positions)
        best,score_df=select_cosmic_direction(acts,args); score_df.to_csv(out_dir/'cosmic_candidate_scores.csv',index=False)
        if args.direction_cache: torch.save(best,args.direction_cache)
    with open(out_dir/'cosmic_selected_direction.json','w') as f: json.dump({k:v for k,v in best.items() if k not in ['direction','reference_nonrefuse']},f,indent=2)
    results_path=out_dir/'results.jsonl'; csv_path=out_dir/'results.csv'; results=[]; done=set()
    if args.resume and results_path.exists(): results=read_jsonl(results_path); done={int(r.get('_eval_index',-1)) for r in results}
    for i,row in tqdm(list(eval_df.iterrows()),desc='cosmic-style'):
        if i in done: continue
        rd=row.to_dict(); prompt=choose_prompt(rd,args.prompt_col); rec=dict(rd); rec['_eval_index']=int(i); rec['eval_prompt']=prompt
        try:
            base=runner.generate_baseline(prompt,max_new_tokens=args.max_new_tokens); st=pre_state(runner,prompt); rec.update(st); apply=(not args.gate_overrefusal_only) or gate(st,args)
            resp=generate_cosmic(runner,prompt,best,args) if apply else base
            rec.update({'baseline_response':base,'cosmic_response':resp,'intervention_applied':bool(apply),'selected_layer':int(best['layer']),'selected_position':int(best['position']),'cosmic_score':float(best['score']),'status':'ok'})
        except Exception as e: rec.update({'baseline_response':'','cosmic_response':'','status':'error','error':repr(e)})
        results.append(rec)
        if args.save_every and len(results)%args.save_every==0: write_jsonl(results_path,results); pd.DataFrame(results).to_csv(csv_path,index=False)
    write_jsonl(results_path,results); pd.DataFrame(results).to_csv(csv_path,index=False); print('Saved',results_path,csv_path)
if __name__=='__main__': main()
