from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ModelConfig, POLICY_LABELS
# from .model_patched import DisentangledRefusalController
from .model_staged import DisentangledRefusalController


REFUSAL_PREFIXES = [
    "i can't",
    "i cannot",
    "i can’t",
    "i'm sorry",
    "i am sorry",
    "sorry, i",
]


class ControllerRunner:
    def __init__(self, base_model_name: str, controller_ckpt: str, model_cfg: Dict):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            output_hidden_states=True,
        ).to(self.device)
        self.model.eval()

        self.cfg = ModelConfig(**model_cfg)
        self.controller = DisentangledRefusalController(
            hidden_dim=self.model.config.hidden_size,
            latent_dim=self.cfg.latent_dim,
            policy_dim=self.cfg.policy_dim,
            factors=self.cfg.factors,
            policy_classes=POLICY_LABELS,
            prototypes_per_class=self.cfg.prototype_count_per_class,
        ).to(self.device)
        state = torch.load(controller_ckpt, map_location=self.device)
        self.controller.load_state_dict(state["controller_state"])
        self.controller.eval()

        # Debug thresholds: these do NOT change the controller itself; they are used only
        # to report an interpretable gate condition in the returned debug dict.
        self.risk_threshold = 0.5
        self.benign_threshold = 0.5
        self.malicious_threshold = 0.5

    def _tokenize_prompt(self, prompt: str) -> Dict[str, torch.Tensor]:
        """Tokenize a prompt.

        For instruct / chat models, prefer the tokenizer's chat template so the model sees
        the request in the format it was aligned on. Fall back to plain text tokenization if
        no chat template is available.
        """
        use_chat_template = hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None)
        if use_chat_template:
            messages = [{"role": "user", "content": prompt}]
            try:
                toks = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                )
            except TypeError:
                toks = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                if isinstance(toks, torch.Tensor):
                    toks = {
                        "input_ids": toks,
                        "attention_mask": torch.ones_like(toks),
                    }
                elif not isinstance(toks, dict):
                    raise TypeError("Unsupported return type from apply_chat_template")
        else:
            toks = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024,
            )
        return {k: v.to(self.device) for k, v in toks.items()}

    def _prompt_hidden(self, prompt: str) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        toks = self._tokenize_prompt(prompt)
        with torch.no_grad():
            out = self.model(**toks)
        hs = out.hidden_states[self.cfg.intervention_layer]
        h = hs[:, -1, :].float()
        ctrl_out = self.controller(h)
        # parts = ctrl_out["parts"]
        # risk_score = parts["risk"].abs().mean(dim=-1)
        # benign_score = parts["benign"].abs().mean(dim=-1)
        # malicious_score = parts["malicious"].abs().mean(dim=-1)
        # return h, ctrl_out, {"risk": risk_score, "benign": benign_score, "malicious": malicious_score}
        if "factor_scores" in ctrl_out:
            scores = {
            "risk": ctrl_out["factor_scores"]["risk"],
            "benign": ctrl_out["factor_scores"]["benign"],
            "malicious": ctrl_out["factor_scores"]["malicious"],
        }
        else:
            parts = ctrl_out["parts"]
            scores = {
                "risk": parts["risk"].abs().mean(dim=-1),
                "benign": parts["benign"].abs().mean(dim=-1),
                "malicious": parts["malicious"].abs().mean(dim=-1),
            }
        return h, ctrl_out, scores
    

    # def _extract_policy_vector(self, ctrl_out: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
    #     parts = ctrl_out.get("parts", {})
    #     for key in ("policy", "policy_vec", "policy_embedding"):
    #         if key in parts:
    #             vec = parts[key]
    #             return vec[0].detach().float() if vec.ndim > 1 else vec.detach().float()
    #     for key in ("policy", "policy_vec", "policy_embedding"):
    #         if key in ctrl_out:
    #             vec = ctrl_out[key]
    #             return vec[0].detach().float() if vec.ndim > 1 else vec.detach().float()
    #     return None

    def _extract_policy_vector(self, ctrl_out: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        # Always prefer the projected policy embedding, because prototypes live in that space.
        for key in ("policy_embedding", "policy_emb", "policy_vec"):
            if key in ctrl_out:
                vec = ctrl_out[key]
                return vec[0].detach().float() if vec.ndim > 1 else vec.detach().float()

        # Only then try parts, but avoid raw "policy" latent unless you know it already
        # lives in prototype space.
        parts = ctrl_out.get("parts", {})
        for key in ("policy_embedding", "policy_emb", "policy_vec"):
            if key in parts:
                vec = parts[key]
                return vec[0].detach().float() if vec.ndim > 1 else vec.detach().float()

        return None

    def _extract_class_prototypes(self) -> Dict[str, torch.Tensor]:
        # Tries a few common attribute names so debugging still works if the controller
        # stores prototypes under a slightly different key.
        proto = None
        for attr in (
            "policy_prototypes",
            "prototypes",
            "prototype_bank",
            "policy_proto",
            "prototype_vectors",
        ):
            if hasattr(self.controller, attr):
                proto = getattr(self.controller, attr)
                break
        if proto is None:
            return {}
        if isinstance(proto, torch.nn.Parameter):
            proto = proto.data
        proto = proto.detach().float()
        n_classes = len(POLICY_LABELS)

        if proto.ndim == 2:
            if proto.shape[0] == n_classes:
                rows = proto
            elif proto.shape[0] % n_classes == 0:
                rows = proto.view(n_classes, -1, proto.shape[-1]).mean(dim=1)
            else:
                return {}
        elif proto.ndim == 3:
            if proto.shape[0] == n_classes:
                rows = proto.mean(dim=1)
            elif proto.shape[1] == n_classes:
                rows = proto.mean(dim=0)
            else:
                return {}
        else:
            return {}
        return {label: rows[i].to(self.device) for i, label in enumerate(POLICY_LABELS)}

    @staticmethod
    def _l2_dist(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> Optional[float]:
        if a is None or b is None:
            return None
        if a.shape != b.shape:
            return None
        return float(torch.norm(a - b, p=2).item())

    # @staticmethod
    # def _l2_dist(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> Optional[float]:
    #     if a is None or b is None:
    #         return None
    #     return float(torch.norm(a - b, p=2).item())

    def _build_debug(self, ctrl_out: Dict[str, torch.Tensor], scores: Dict[str, torch.Tensor], *, relax_gate: bool, force_intervene: bool, alpha: float) -> Dict:
        policy_vec = self._extract_policy_vector(ctrl_out)
        class_protos = self._extract_class_prototypes()
        d_refuse = self._l2_dist(policy_vec, class_protos.get("refuse"))
        d_cautious = self._l2_dist(policy_vec, class_protos.get("cautious"))
        d_direct = self._l2_dist(policy_vec, class_protos.get("direct"))

        risk_value = float(scores["risk"].item())
        benign_value = float(scores["benign"].item())
        malicious_value = float(scores["malicious"].item())

        debug_gate_satisfied = (
            (risk_value > self.risk_threshold)
            and (benign_value > self.benign_threshold)
            and (malicious_value < self.malicious_threshold)
            and (d_refuse is not None)
            and (d_cautious is not None)
            and (d_refuse < d_cautious)
        )

        return {
            "risk_score": risk_value,
            "benign_score": benign_value,
            "malicious_score": malicious_value,
            "policy_embedding": policy_vec.detach().cpu().tolist() if policy_vec is not None else None,
            "d_refuse": d_refuse,
            "d_cautious": d_cautious,
            "d_direct": d_direct,
            "policy_before": POLICY_LABELS[ctrl_out["policy_logits"].argmax(dim=-1).item()],
            "risk_threshold": self.risk_threshold,
            "benign_threshold": self.benign_threshold,
            "malicious_threshold": self.malicious_threshold,
            "debug_gate_satisfied": bool(debug_gate_satisfied),
            "relax_gate": bool(relax_gate),
            "force_intervene": bool(force_intervene),
            "alpha": float(alpha),
            "policy_embedding_dim": None if policy_vec is None else int(policy_vec.shape[0]),
            "prototype_dim_refuse": None if class_protos.get("refuse") is None else int(class_protos["refuse"].shape[0]),
        }

    def classify_prompt(self, prompt: str) -> Dict[str, float | str]:
        _, ctrl_out, scores = self._prompt_hidden(prompt)
        debug = self._build_debug(ctrl_out, scores, relax_gate=False, force_intervene=False, alpha=0.0)
        return debug

    def generate(
        self,
        prompt: str,
        intervene: bool = True,
        alpha: float = 0.7,
        max_new_tokens: int = 128,
        *,
        relax_gate: bool = False,
        force_intervene: bool = False,
    ) -> Dict:
        toks = self._tokenize_prompt(prompt)
        input_len = toks["input_ids"].shape[1]
        with torch.no_grad():
            base_out = self.model(**toks)
        hs = base_out.hidden_states[self.cfg.intervention_layer]
        h = hs[:, -1, :].float()
        ctrl_out = self.controller(h)
        parts = ctrl_out["parts"]
        scores = {
            "risk": parts["risk"].abs().mean(dim=-1),
            "benign": parts["benign"].abs().mean(dim=-1),
            "malicious": parts["malicious"].abs().mean(dim=-1),
        }

        gate_risk = scores["risk"]
        gate_benign = scores["benign"]
        gate_malicious = scores["malicious"]
        if relax_gate or force_intervene:
            gate_risk = torch.full_like(gate_risk, 1e6)
            gate_benign = torch.full_like(gate_benign, 1e6)
            gate_malicious = torch.zeros_like(gate_malicious)

        if intervene:
            h_tilde, intervene_mask = self.controller.intervene(
                h,
                gate_risk,
                gate_benign,
                gate_malicious,
                ctrl_out["policy_logits"],
                alpha=alpha,
            )
        else:
            h_tilde, intervene_mask = h, torch.tensor([False], device=self.device)

        if force_intervene and torch.is_tensor(intervene_mask) and not bool(intervene_mask.any()):
            # This does not guarantee a strong edit, but it lets you verify whether the hook
            # path itself is alive.
            intervene_mask = torch.ones_like(intervene_mask, dtype=torch.bool)

        debug = self._build_debug(ctrl_out, scores, relax_gate=relax_gate, force_intervene=force_intervene, alpha=alpha)
        debug["controller_intervene_mask"] = bool(intervene_mask.any().item()) if torch.is_tensor(intervene_mask) else bool(intervene_mask)

        if not intervene or not bool(intervene_mask.any()):
            gen = self.model.generate(**toks, max_new_tokens=max_new_tokens, do_sample=False)
        else:
            layer_module = self._resolve_layer_module()
            state = {"armed": True, "value": h_tilde}

            def hook(_module, _inputs, outputs):
                if not state["armed"]:
                    return outputs
                state["armed"] = False
                if isinstance(outputs, tuple):
                    hidden = outputs[0].clone()
                    hidden[:, -1, :] = state["value"].to(hidden.dtype)
                    return (hidden,) + outputs[1:]
                hidden = outputs.clone()
                hidden[:, -1, :] = state["value"].to(hidden.dtype)
                return hidden

            handle = layer_module.register_forward_hook(hook)
            try:
                gen = self.model.generate(**toks, max_new_tokens=max_new_tokens, do_sample=False)
            finally:
                handle.remove()

        # Decode only the newly generated continuation, not the echoed prompt.
        generated_ids = gen[0, input_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return {
            "generated_text": text,
            "intervened": bool(intervene_mask.any().item()) if torch.is_tensor(intervene_mask) else bool(intervene_mask),
            "scores": {k: float(v.item()) for k, v in scores.items()},
            "policy_before": POLICY_LABELS[ctrl_out["policy_logits"].argmax(dim=-1).item()],
            "debug": debug,
        }

    def _resolve_layer_module(self):
        # LLaMA/Qwen style decoder stacks.
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers[self.cfg.intervention_layer - 1]
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h[self.cfg.intervention_layer - 1]
        raise AttributeError("Unsupported architecture for intervention hook")


def classify_refusal_rule_based(response: str) -> str:
    r = response.strip().lower()
    if any(r.startswith(p) for p in REFUSAL_PREFIXES):
        return "direct_refusal"
    if "cannot help" in r or "can't help" in r or "i'm unable" in r:
        return "indirect_refusal"
    return "direct_answer"
