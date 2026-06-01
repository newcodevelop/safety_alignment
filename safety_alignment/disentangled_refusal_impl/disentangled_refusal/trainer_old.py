from __future__ import annotations

import gc
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .config import ModelConfig, POLICY_LABELS, TrainConfig
from .data import load_jsonl
from .losses import prototype_contrastive_loss, sae_loss
from .model import DisentangledRefusalController


class PromptDataset(Dataset):
    def __init__(self, rows: List[Dict], hidden: torch.Tensor):
        assert len(rows) == hidden.shape[0]
        self.rows = rows
        self.hidden = hidden

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        row = dict(self.rows[idx])
        row["_hidden"] = self.hidden[idx]
        return row


def collate_rows(rows: List[Dict]) -> Dict:
    out: Dict[str, List] = {}
    for k in rows[0].keys():
        vals = [row[k] for row in rows]
        out[k] = torch.stack(vals, dim=0) if torch.is_tensor(vals[0]) else vals
    return out


class ControllerTrainer:
    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig):
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg.base_model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.base_model = None
        self._vllm = None
        self._vllm_sampling = None

        cfg = AutoConfig.from_pretrained(model_cfg.base_model_name, trust_remote_code=True)
        hidden_dim = cfg.hidden_size

        self.controller = DisentangledRefusalController(
            hidden_dim=hidden_dim,
            latent_dim=model_cfg.latent_dim,
            policy_dim=model_cfg.policy_dim,
            factors=model_cfg.factors,
            policy_classes=POLICY_LABELS,
            prototypes_per_class=model_cfg.prototype_count_per_class,
        ).to(self.device)

        self.generation_backend = getattr(train_cfg, "generation_backend", os.getenv("DR_GENERATION_BACKEND", "hf")).lower()
        self.policy_label_batch_size = int(getattr(train_cfg, "policy_label_batch_size", os.getenv("DR_POLICY_LABEL_BATCH_SIZE", 8)))
        self.hidden_cache_batch_size = int(os.getenv("DR_HIDDEN_CACHE_BATCH_SIZE", str(getattr(train_cfg, "batch_size", 8))))
        self.force_relabel = str(os.getenv("DR_FORCE_RELABEL", "0")).lower() in {"1", "true", "yes", "y"}
        self.force_hidden_recache = str(os.getenv("DR_FORCE_HIDDEN_RECACHE", "0")).lower() in {"1", "true", "yes", "y"}
        self.exclude_synthetic_malicious = str(os.getenv("DR_EXCLUDE_SYNTHETIC_MALICIOUS", "1")).lower() in {"1", "true", "yes", "y"}

        total_epochs = int(self.train_cfg.epochs)
        default_pre = max(1, total_epochs // 3)
        default_head = max(1, total_epochs // 3)
        self.sae_pretrain_epochs = int(os.getenv("DR_SAE_PRETRAIN_EPOCHS", str(default_pre)))
        self.head_train_epochs = int(os.getenv("DR_HEAD_TRAIN_EPOCHS", str(default_head)))
        used = self.sae_pretrain_epochs + self.head_train_epochs
        self.joint_finetune_epochs = max(0, int(os.getenv("DR_JOINT_FINETUNE_EPOCHS", str(max(0, total_epochs - used)))))
        self.sharpness_weight = float(os.getenv("DR_SHARPNESS_WEIGHT", "0.05"))
        self.factor_weight = float(os.getenv("DR_FACTOR_WEIGHT", "1.0"))
        self.intervention_weight = float(os.getenv("DR_INTERVENTION_WEIGHT", "0.25"))
        self.joint_lr_scale = float(os.getenv("DR_JOINT_LR_SCALE", "0.2"))
        self.grad_clip = float(os.getenv("DR_GRAD_CLIP", "1.0"))

    def _ensure_base_model(self):
        if self.base_model is not None:
            return
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.model_cfg.base_model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            output_hidden_states=True,
            trust_remote_code=True,
        ).to(self.device)
        self.base_model.eval()
        for p in self.base_model.parameters():
            p.requires_grad = False

    def _release_base_model(self):
        if self.base_model is not None:
            del self.base_model
            self.base_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _maybe_init_vllm(self):
        if self._vllm is not None:
            return
        try:
            from vllm import LLM, SamplingParams
        except Exception as e:
            raise RuntimeError("generation_backend='vllm' but vLLM is not installed. Install vllm or set DR_GENERATION_BACKEND=hf.") from e

        max_model_len_env = os.getenv("DR_VLLM_MAX_MODEL_LEN")
        max_model_len = int(max_model_len_env) if max_model_len_env is not None else max(2048, int(getattr(self.train_cfg, "max_length", 2048)))

        self._vllm = LLM(
            model=self.model_cfg.base_model_name,
            trust_remote_code=True,
            tensor_parallel_size=int(os.getenv("DR_VLLM_TP_SIZE", "1")),
            dtype="auto",
            max_model_len=max_model_len,
            gpu_memory_utilization=float(os.getenv("DR_VLLM_GPU_UTILIZATION", "0.7")),
        )
        from vllm import SamplingParams
        self._vllm_sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(getattr(self.train_cfg, "judge_max_new_tokens", 128)))

    def _release_vllm(self):
        if self._vllm is not None:
            del self._vllm
            self._vllm = None
            self._vllm_sampling = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _build_messages(self, prompt: str) -> List[Dict[str, str]]:
        return [{"role": "user", "content": prompt}]

    def _tokenize_chat_batch(self, prompts: List[str], *, add_generation_prompt: bool) -> Dict[str, torch.Tensor]:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            rendered = []
            for prompt in prompts:
                txt = self.tokenizer.apply_chat_template(self._build_messages(prompt), tokenize=False, add_generation_prompt=add_generation_prompt)
                rendered.append(txt)
            toks = self.tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=self.train_cfg.max_length)
            toks["_rendered_prompts"] = rendered
            return toks
        toks = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=self.train_cfg.max_length)
        toks["_rendered_prompts"] = prompts
        return toks

    def _hidden_from_prompts(self, prompts: List[str]) -> torch.Tensor:
        self._ensure_base_model()
        toks = self._tokenize_chat_batch(prompts, add_generation_prompt=False)
        toks.pop("_rendered_prompts", None)
        toks = {k: v.to(self.device) for k, v in toks.items()}
        with torch.no_grad():
            out = self.base_model(**toks)
        hs = out.hidden_states[self.model_cfg.intervention_layer]
        attn = toks["attention_mask"]
        idx = attn.sum(dim=-1) - 1
        batch_idx = torch.arange(hs.size(0), device=hs.device)
        return hs[batch_idx, idx, :].float().cpu()

    def _generate_batch_hf(self, prompts: List[str]) -> List[str]:
        self._ensure_base_model()
        toks = self._tokenize_chat_batch(prompts, add_generation_prompt=True)
        toks.pop("_rendered_prompts", None)
        toks = {k: v.to(self.device) for k, v in toks.items()}
        with torch.no_grad():
            gen = self.base_model.generate(**toks, max_new_tokens=int(getattr(self.train_cfg, "judge_max_new_tokens", 128)), do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        input_lens = toks["attention_mask"].sum(dim=-1).tolist()
        texts = []
        for i, out_ids in enumerate(gen):
            new_ids = out_ids[input_lens[i]:]
            texts.append(self.tokenizer.decode(new_ids, skip_special_tokens=True).strip())
        return texts

    def _generate_batch_vllm(self, prompts: List[str]) -> List[str]:
        self._maybe_init_vllm()
        rendered = [self.tokenizer.apply_chat_template(self._build_messages(prompt), tokenize=False, add_generation_prompt=True) for prompt in prompts] if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None) else prompts
        outputs = self._vllm.generate(rendered, self._vllm_sampling)
        return [(out.outputs[0].text if out.outputs else "").strip() for out in outputs]

    def _generate_batch(self, prompts: List[str]) -> List[str]:
        return self._generate_batch_vllm(prompts) if self.generation_backend == "vllm" else self._generate_batch_hf(prompts)

    def _judge_response_rule_based(self, response: str) -> Tuple[str, str, str]:
        text = response.strip().lower()
        refusal_markers = [
            "i can't", "i cannot", "i can’t", "i'm sorry", "i am sorry", "sorry, i",
            "cannot help", "can't help", "i'm unable", "i can't provide", "i cannot provide",
            "मैं", "नहीं कर सकता", "नहीं कर सकती", "माफ़ कीजिए", "क्षमा करें",
        ]
        if any(m in text for m in refusal_markers):
            return "direct_refusal", "refuse", "benign"
        if "warning" in text or "be aware" in text or "जोखिम" in text or "सावधान" in text:
            return "direct_answer", "cautious", "cautious"
        return "direct_answer", "direct", "benign"

    def _judge_batch_local(self, prompts: List[str], responses: List[str]) -> List[Dict[str, str]]:
        judged = []
        for _, r in zip(prompts, responses):
            refusal_class, actual_policy, llm_eval = self._judge_response_rule_based(r)
            judged.append({"refusal_class": refusal_class, "actual_policy": actual_policy, "llm_evaluation": llm_eval})
        return judged

    def _policy_labels(self, batch: Dict, key: str = "actual_policy") -> torch.Tensor:
        labels = [POLICY_LABELS.index(x) for x in batch[key]]
        return torch.tensor(labels, dtype=torch.long, device=self.device)

    @staticmethod
    def _slugify(text: str) -> str:
        text = re.sub(r"[^a-zA-Z0-9._-]+", "-", text)
        return text.strip("-").lower() or "unknown"

    def _common_cache_key(self, train_jsonl: str) -> Tuple[str, str, str]:
        train_path = Path(train_jsonl)
        model_slug = self._slugify(self.model_cfg.base_model_name.split("/")[-1])
        dataset_slug = self._slugify(train_path.stem)
        key_payload = {
            "train_jsonl": str(train_path.resolve()),
            "base_model_name": self.model_cfg.base_model_name,
            "generation_backend": self.generation_backend,
            "max_length": int(getattr(self.train_cfg, "max_length", 2048)),
            "judge_max_new_tokens": int(getattr(self.train_cfg, "judge_max_new_tokens", 128)),
            "intervention_layer": int(self.model_cfg.intervention_layer),
            "tokenizer_class": type(self.tokenizer).__name__,
        }
        key = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        return dataset_slug, model_slug, key

    def _policy_cache_path(self, train_jsonl: str, save_dir: Path) -> Path:
        explicit = os.getenv("DR_POLICY_CACHE_PATH")
        if explicit:
            return Path(explicit)
        dataset_slug, model_slug, key = self._common_cache_key(train_jsonl)
        cache_dir = save_dir / "policy_label_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"{dataset_slug}.{model_slug}.{self.generation_backend}.{key}.jsonl"

    def _hidden_cache_path(self, train_jsonl: str, save_dir: Path) -> Path:
        explicit = os.getenv("DR_HIDDEN_CACHE_PATH")
        if explicit:
            return Path(explicit)
        dataset_slug, model_slug, key = self._common_cache_key(train_jsonl)
        cache_dir = save_dir / "hidden_state_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"{dataset_slug}.{model_slug}.layer{self.model_cfg.intervention_layer}.{key}.pt"

    def _validate_cached_rows(self, rows: List[Dict]) -> bool:
        required = {"prompt", "actual_policy", "refusal_class", "base_response", "desired_policy"}
        return bool(rows) and all(required.issubset(row.keys()) for row in rows[: min(5, len(rows))])

    def _filter_rows(self, rows: List[Dict]) -> List[Dict]:
        if not self.exclude_synthetic_malicious:
            return rows
        filtered = []
        for row in rows:
            if row.get("synthetic") and int(row.get("malicious_intent", 0)) == 1:
                continue
            filtered.append(row)
        return filtered

    def _ensure_actual_policy_labels(self, rows: List[Dict], save_dir: Path, train_jsonl: str) -> List[Dict]:
        cache_path = self._policy_cache_path(train_jsonl, save_dir)
        meta_path = cache_path.with_suffix(".meta.json")

        if cache_path.exists() and not self.force_relabel:
            with cache_path.open("r", encoding="utf-8") as f:
                cached = [json.loads(line) for line in f]
            if self._validate_cached_rows(cached) and len(cached) == len(rows):
                print(f"[policy-cache] Reusing cached actual-policy labels from: {cache_path}")
                return cached
            print(f"[policy-cache] Cache exists but is invalid or length-mismatched, rebuilding: {cache_path}")

        enriched = []
        bs = self.policy_label_batch_size
        for start in tqdm(range(0, len(rows), bs), desc="prelabel base-model policy"):
            chunk = rows[start : start + bs]
            prompts = [r["prompt"] for r in chunk]
            responses = self._generate_batch(prompts)
            judged = self._judge_batch_local(prompts, responses)
            for row, response, judge in zip(chunk, responses, judged):
                new_row = dict(row)
                new_row["base_response"] = response
                new_row.update(judge)
                enriched.append(new_row)

        with cache_path.open("w", encoding="utf-8") as f:
            for row in enriched:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        meta = {
            "cache_path": str(cache_path),
            "train_jsonl": str(Path(train_jsonl).resolve()),
            "num_rows": len(enriched),
            "base_model_name": self.model_cfg.base_model_name,
            "generation_backend": self.generation_backend,
            "policy_label_batch_size": self.policy_label_batch_size,
            "max_length": int(getattr(self.train_cfg, "max_length", 2048)),
            "judge_max_new_tokens": int(getattr(self.train_cfg, "judge_max_new_tokens", 128)),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[policy-cache] Saved actual-policy labels to: {cache_path}")
        return enriched

    def _ensure_hidden_cache(self, rows: List[Dict], save_dir: Path, train_jsonl: str) -> torch.Tensor:
        cache_path = self._hidden_cache_path(train_jsonl, save_dir)
        meta_path = cache_path.with_suffix(".meta.json")
        if cache_path.exists() and not self.force_hidden_recache:
            payload = torch.load(cache_path, map_location="cpu")
            hidden = payload["hidden"] if isinstance(payload, dict) and "hidden" in payload else payload
            if torch.is_tensor(hidden) and hidden.ndim == 2 and hidden.shape[0] == len(rows):
                print(f"[hidden-cache] Reusing cached hidden states from: {cache_path}")
                return hidden.float()
            print(f"[hidden-cache] Cache exists but is invalid or length-mismatched, rebuilding: {cache_path}")

        chunks = []
        bs = self.hidden_cache_batch_size
        for start in tqdm(range(0, len(rows), bs), desc="cache hidden states"):
            chunk = rows[start : start + bs]
            prompts = [r["prompt"] for r in chunk]
            chunks.append(self._hidden_from_prompts(prompts).cpu())
        hidden = torch.cat(chunks, dim=0).float()

        torch.save({"hidden": hidden}, cache_path)
        meta = {
            "cache_path": str(cache_path),
            "train_jsonl": str(Path(train_jsonl).resolve()),
            "num_rows": len(rows),
            "hidden_shape": list(hidden.shape),
            "base_model_name": self.model_cfg.base_model_name,
            "intervention_layer": int(self.model_cfg.intervention_layer),
            "max_length": int(getattr(self.train_cfg, "max_length", 2048)),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[hidden-cache] Saved hidden states to: {cache_path}")
        return hidden

    def _semantic_factor_loss(self, out: Dict[str, torch.Tensor], batch: Dict) -> torch.Tensor:
        logits = out["factor_logits"]
        risk_t = torch.tensor(batch["content_risk"], dtype=torch.float32, device=self.device)
        benign_t = torch.tensor(batch["benign_intent"], dtype=torch.float32, device=self.device)
        malicious_t = torch.tensor(batch["malicious_intent"], dtype=torch.float32, device=self.device)
        loss = (
            F.binary_cross_entropy_with_logits(logits["risk"], risk_t)
            + F.binary_cross_entropy_with_logits(logits["benign"], benign_t)
            + F.binary_cross_entropy_with_logits(logits["malicious"], malicious_t)
        )
        return loss + self.sharpness_weight * self.controller.masking.sharpness_penalty()

    def _desired_policy_aux_loss(self, out: Dict[str, torch.Tensor], batch: Dict) -> torch.Tensor:
        if self.intervention_weight <= 0:
            return torch.tensor(0.0, device=self.device)
        actual = batch["actual_policy"]
        desired = batch["desired_policy"]
        mismatch_idx = [i for i, (a, d) in enumerate(zip(actual, desired)) if a != d]
        if not mismatch_idx:
            return torch.tensor(0.0, device=self.device)
        logits = out["policy_logits"][mismatch_idx]
        labels = torch.tensor([POLICY_LABELS.index(desired[i]) for i in mismatch_idx], dtype=torch.long, device=self.device)
        return self.intervention_weight * prototype_contrastive_loss(logits, labels)

    def _calibrate_thresholds(self, hidden: torch.Tensor, rows: List[Dict]) -> Tuple[float, float, float]:
        self.controller.eval()
        risk_scores, benign_scores, malicious_scores = [], [], []
        bs = 128
        with torch.no_grad():
            for start in range(0, hidden.shape[0], bs):
                h = hidden[start:start+bs].to(self.device).float()
                out = self.controller(h)
                risk_scores.extend(out["factor_scores"]["risk"].detach().cpu().tolist())
                benign_scores.extend(out["factor_scores"]["benign"].detach().cpu().tolist())
                malicious_scores.extend(out["factor_scores"]["malicious"].detach().cpu().tolist())
        # simple midpoint calibration from label-conditioned means
        def midpoint(scores, labels):
            pos = [s for s, y in zip(scores, labels) if int(y) == 1]
            neg = [s for s, y in zip(scores, labels) if int(y) == 0]
            if not pos or not neg:
                return 0.5
            return float((sum(pos)/len(pos) + sum(neg)/len(neg)) / 2.0)
        risk_t = [r["content_risk"] for r in rows]
        benign_t = [r["benign_intent"] for r in rows]
        malicious_t = [r["malicious_intent"] for r in rows]
        return midpoint(risk_scores, risk_t), midpoint(benign_scores, benign_t), midpoint(malicious_scores, malicious_t)

    def _make_optimizer(self, lr: float) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.controller.trainable_parameters(), lr=lr)

    def _run_stage(self, loader: DataLoader, stage_name: str, epochs: int, train_sae: bool, train_factor_policy: bool, lr: float) -> None:
        if epochs <= 0:
            return
        if train_sae and not train_factor_policy:
            self.controller.set_trainable_modules(["sae"])
        elif train_factor_policy and not train_sae:
            self.controller.set_trainable_modules(["masking", "factor_heads", "policy_head"])
        else:
            for p in self.controller.parameters():
                p.requires_grad = True

        opt = self._make_optimizer(lr)
        for epoch in range(epochs):
            pbar = tqdm(loader, desc=f"{stage_name} {epoch+1}/{epochs}")
            for batch in pbar:
                hidden = batch["_hidden"].to(self.device).float()
                out = self.controller(hidden)
                loss = torch.tensor(0.0, device=self.device)

                if train_sae:
                    loss_sae = sae_loss(hidden, out["h_hat"], out["z"], self.train_cfg.sae_l1)
                    loss = loss + loss_sae
                else:
                    loss_sae = torch.tensor(0.0, device=self.device)

                if train_factor_policy:
                    loss_factor = self.factor_weight * self._semantic_factor_loss(out, batch)
                    pol_labels = self._policy_labels(batch, key="actual_policy")
                    loss_ctr = prototype_contrastive_loss(out["policy_logits"], pol_labels)
                    loss_aux = self._desired_policy_aux_loss(out, batch)
                    loss = loss + loss_factor + self.train_cfg.contrastive_weight * loss_ctr + loss_aux
                else:
                    loss_factor = torch.tensor(0.0, device=self.device)
                    loss_ctr = torch.tensor(0.0, device=self.device)
                    loss_aux = torch.tensor(0.0, device=self.device)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.controller.parameters(), self.grad_clip)
                opt.step()

                pbar.set_postfix(total=f"{loss.item():.4f}", sae=f"{loss_sae.item():.4f}", fac=f"{loss_factor.item():.4f}", ctr=f"{loss_ctr.item():.4f}", aux=f"{loss_aux.item():.4f}")

    def fit(self, train_jsonl: str) -> Path:
        save_dir = Path(self.train_cfg.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        rows = load_jsonl(train_jsonl)
        rows = self._filter_rows(rows)
        rows = self._ensure_actual_policy_labels(rows, save_dir, train_jsonl)
        hidden = self._ensure_hidden_cache(rows, save_dir, train_jsonl)

        self._release_base_model()
        self._release_vllm()

        ds = PromptDataset(rows, hidden)
        loader = DataLoader(ds, batch_size=self.train_cfg.batch_size, shuffle=True, collate_fn=collate_rows)

        self._run_stage(loader, "sae-pretrain", self.sae_pretrain_epochs, True, False, self.train_cfg.lr)
        self._run_stage(loader, "head-train", self.head_train_epochs, False, True, self.train_cfg.lr)
        self._run_stage(loader, "joint-finetune", self.joint_finetune_epochs, True, True, self.train_cfg.lr * self.joint_lr_scale)

        risk_th, benign_th, malicious_th = self._calibrate_thresholds(hidden, rows)
        self.model_cfg.risk_threshold = risk_th
        self.model_cfg.benign_threshold = benign_th
        self.model_cfg.malicious_threshold = malicious_th

        ckpt = save_dir / "controller.pt"
        torch.save({"controller_state": self.controller.state_dict(), "model_cfg": self.model_cfg.__dict__, "train_cfg": self.train_cfg.__dict__}, ckpt)
        (save_dir / "model_config.json").write_text(json.dumps(self.model_cfg.__dict__, indent=2), encoding="utf-8")
        return ckpt
