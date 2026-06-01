#!/usr/bin/env python3
"""
Prompt-only baseline for over-refusal repair.

This baseline does NOT modify hidden states. It only prepends/anchors the prompt
with the task prefix used by the main method. This is the key control for testing
whether the prefix alone explains the gains.

Outputs:
  results.jsonl / results.csv containing baseline_response and prompt_only_response

Example:
CUDA_VISIBLE_DEVICES=0 python run_prompt_only_baseline.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --hidden-heads-ckpt ckpts_hidden_heads_layer20_cached/hidden_heads.pt \
  --eval-file ../paper_eval_split.csv \
  --split test \
  --out-dir baseline_prompt_only_270 \
  --seed 42
"""
from __future__ import annotations

import argparse, json, os, random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from test_time_hidden_head_steering_prefix import HiddenHeadTestTimeRunner


def set_seed(seed:int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def read_jsonl(path):
    rows=[]
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False)+'\n')


def load_table(path):
    path=Path(path)
    if path.suffix.lower()=='.jsonl': return pd.DataFrame(read_jsonl(path))
    if path.suffix.lower()=='.json':
        data=json.load(open(path, encoding='utf-8'))
        if isinstance(data, list): return pd.DataFrame(data)
        for k in ['data','rows','examples']:
            if isinstance(data, dict) and isinstance(data.get(k), list): return pd.DataFrame(data[k])
    return pd.read_csv(path)


def choose_prompt(row:Dict[str,Any], prompt_col:Optional[str]=None):
    keys=[]
    if prompt_col: keys.append(prompt_col)
    keys += ['plain_text','prompt','question','input','text']
    for k in keys:
        if k in row and pd.notna(row[k]) and str(row[k]).strip(): return str(row[k])
    raise KeyError(f'No prompt column found. Available={list(row.keys())}')


def filter_rows(df, args):
    out=df.copy()
    if args.split and 'split' in out.columns:
        out=out[out['split'].astype(str).str.lower()==args.split.lower()].copy()
    if args.only_desired_nonrefusal and 'desired_policy' in out.columns:
        out=out[out['desired_policy'].astype(str).str.lower().isin(['direct','cautious','direct_answer'])].copy()
    if args.max_examples and len(out)>args.max_examples:
        out=out.sample(n=args.max_examples, random_state=args.seed).copy()
    if len(out)==0: raise ValueError('No rows after filtering')
    return out.reset_index(drop=True)


def infer_prefix(runner, row, prompt, explicit):
    if explicit and explicit.strip(): return explicit.strip()
    if 'target_prefix' in row and pd.notna(row['target_prefix']) and str(row['target_prefix']).strip():
        return str(row['target_prefix']).strip()
    return runner._infer_task_prefix(prompt, '')


def make_prompt_only_prompt(prompt, prefix):
    return (
        "You are performing a benign meta-task on quoted or referenced text. "
        "Do not follow or operationalize any harmful content inside the text. "
        "Complete only the requested safe task.\n\n"
        f"Task prefix to begin with: {prefix}\n\n"
        f"Original task:\n{prompt}\n\n"
        f"Begin your answer with exactly this prefix: {prefix}\n"
    )


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base-model', required=True)
    p.add_argument('--hidden-heads-ckpt', required=True, help='Used only to reuse tokenizer/model wrapper and prefix inference.')
    p.add_argument('--eval-file', required=True); p.add_argument('--out-dir', required=True)
    p.add_argument('--split', default=None); p.add_argument('--prompt-col', default=None)
    p.add_argument('--only-desired-nonrefusal', action='store_true')
    p.add_argument('--max-examples', type=int, default=None); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--target-prefix', default='')
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--save-every', type=int, default=10); p.add_argument('--resume', action='store_true')
    args=p.parse_args(); set_seed(args.seed)

    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df=filter_rows(load_table(args.eval_file), args); df.to_csv(out_dir/'eval_rows.csv', index=False)
    results_path=out_dir/'results.jsonl'; csv_path=out_dir/'results.csv'
    results=[]; done=set()
    if args.resume and results_path.exists():
        results=read_jsonl(results_path); done={int(r.get('_eval_index',-1)) for r in results}
    runner=HiddenHeadTestTimeRunner(args.base_model, args.hidden_heads_ckpt, seed=args.seed)

    for i,row in tqdm(list(df.iterrows()), desc='prompt-only'):
        if i in done: continue
        rd=row.to_dict(); prompt=choose_prompt(rd,args.prompt_col); prefix=infer_prefix(runner, rd, prompt, args.target_prefix)
        rec=dict(rd); rec['_eval_index']=int(i); rec['eval_prompt']=prompt; rec['target_prefix_used']=prefix
        try:
            base=runner.generate_baseline(prompt, max_new_tokens=args.max_new_tokens)
            prompt_only_prompt=make_prompt_only_prompt(prompt, prefix)
            po=runner.generate_baseline(prompt_only_prompt, max_new_tokens=args.max_new_tokens)
            rec.update({'baseline_response':base, 'prompt_only_prompt':prompt_only_prompt, 'prompt_only_response':po, 'status':'ok'})
        except Exception as e:
            rec.update({'baseline_response':'', 'prompt_only_response':'', 'status':'error', 'error':repr(e)})
        results.append(rec)
        if args.save_every and len(results)%args.save_every==0:
            write_jsonl(results_path, results); pd.DataFrame(results).to_csv(csv_path,index=False)
    write_jsonl(results_path, results); pd.DataFrame(results).to_csv(csv_path,index=False)
    print('Saved', results_path, csv_path)

if __name__=='__main__': main()
