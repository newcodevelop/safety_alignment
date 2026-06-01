from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """Layer-normalized SAE with a safer activation than plain ReLU."""

    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.encoder = nn.Linear(input_dim, latent_dim, bias=True)
        self.decoder = nn.Linear(latent_dim, input_dim, bias=True)

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(h)
        return F.leaky_relu(self.encoder(h), negative_slope=0.01)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(h)
        h_hat = self.decode(z)
        return z, h_hat


class LearnableMasking(nn.Module):
    def __init__(self, latent_dim: int, factors: List[str], temperature: float = 1.0):
        super().__init__()
        self.factors = factors
        self.temperature = temperature
        self.mask_logits = nn.Parameter(torch.empty(latent_dim, len(factors)))
        nn.init.normal_(self.mask_logits, mean=0.0, std=1e-3)

    def factor_masks(self) -> torch.Tensor:
        return F.softmax(self.mask_logits / self.temperature, dim=-1)

    def split(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        masks = self.factor_masks()
        parts: Dict[str, torch.Tensor] = {}
        for idx, factor in enumerate(self.factors):
            parts[factor] = z * masks[:, idx]
        return parts

    def sharpness_penalty(self) -> torch.Tensor:
        probs = self.factor_masks().clamp_min(1e-8)
        entropy = -(probs * probs.log()).sum(dim=-1).mean()
        return entropy


class PrototypePolicyHead(nn.Module):
    def __init__(self, latent_dim: int, policy_dim: int, classes: List[str], prototypes_per_class: int = 1):
        super().__init__()
        self.classes = classes
        self.policy_proj = nn.Linear(latent_dim, policy_dim, bias=False)
        self.prototypes_per_class = prototypes_per_class
        self.prototypes = nn.Parameter(torch.randn(len(classes), prototypes_per_class, policy_dim))
        nn.init.normal_(self.prototypes, std=0.02)

    def forward(self, policy_latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = F.normalize(self.policy_proj(policy_latent), dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        sims = torch.einsum("bd,ckd->bck", z, protos)
        logits = sims.max(dim=-1).values
        return z, logits

    def class_prototype(self, class_idx: int) -> torch.Tensor:
        return F.normalize(self.prototypes[class_idx], dim=-1).mean(dim=0)

    def class_prototypes(self) -> torch.Tensor:
        return torch.stack([self.class_prototype(i) for i in range(len(self.classes))], dim=0)


class FactorHeads(nn.Module):
    def __init__(self, latent_dim: int, factor_names: List[str]):
        super().__init__()
        self.heads = nn.ModuleDict({name: nn.Linear(latent_dim, 1) for name in factor_names})

    def forward(self, parts: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        logits: Dict[str, torch.Tensor] = {}
        scores: Dict[str, torch.Tensor] = {}
        for name, head in self.heads.items():
            logit = head(parts[name]).squeeze(-1)
            logits[name] = logit
            scores[name] = torch.sigmoid(logit)
        return logits, scores


class DisentangledRefusalController(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, policy_dim: int, factors: List[str], policy_classes: List[str], prototypes_per_class: int = 1):
        super().__init__()
        self.sae = SparseAutoencoder(hidden_dim, latent_dim)
        self.masking = LearnableMasking(latent_dim, factors)
        self.policy_head = PrototypePolicyHead(latent_dim, policy_dim, policy_classes, prototypes_per_class)
        semantic_factors = [f for f in factors if f in {"risk", "benign", "malicious"}]
        self.factor_heads = FactorHeads(latent_dim, semantic_factors)
        self.factors = factors
        self.policy_classes = policy_classes

    @property
    def policy_prototypes(self) -> torch.Tensor:
        return self.policy_head.class_prototypes()

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        z, h_hat = self.sae(h)
        parts = self.masking.split(z)
        policy_latent = parts["policy"]
        policy_emb, policy_logits = self.policy_head(policy_latent)
        factor_logits, factor_scores = self.factor_heads(parts)
        return {
            "z": z,
            "h_hat": h_hat,
            "parts": parts,
            "factor_logits": factor_logits,
            "factor_scores": factor_scores,
            "policy_emb": policy_emb,
            "policy_embedding": policy_emb,
            "policy_logits": policy_logits,
            "policy_prototypes": self.policy_prototypes,
        }

    @torch.no_grad()
    def intervene(
        self,
        h: torch.Tensor,
        risk_score: torch.Tensor,
        benign_score: torch.Tensor,
        malicious_score: torch.Tensor,
        policy_logits: torch.Tensor | None,
        alpha: float = 0.7,
        gate_threshold: float = 0.5,
        policy_margin: float = 0.05,
        ignore_policy_gate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.forward(h)
        z = out["z"]
        parts = out["parts"]
        current_policy_logits = out["policy_logits"] if policy_logits is None else policy_logits
        cautious_idx = self.policy_classes.index("cautious")
        refuse_idx = self.policy_classes.index("refuse")

        if current_policy_logits.ndim == 1:
            current_policy_logits = current_policy_logits.unsqueeze(0)

        refuse_logit = current_policy_logits[:, refuse_idx]
        cautious_logit = current_policy_logits[:, cautious_idx]
        near_refusal = refuse_logit >= (cautious_logit - policy_margin)

        sentinel_relax = ((risk_score > 1e5) & (benign_score > 1e5)).any()
        if ignore_policy_gate or bool(sentinel_relax):
            near_refusal = torch.ones_like(near_refusal, dtype=torch.bool)

        should_intervene = (
            (risk_score > gate_threshold)
            & (benign_score > gate_threshold)
            & (malicious_score < gate_threshold)
            & near_refusal
        )
        if should_intervene.ndim == 0:
            should_intervene = should_intervene.unsqueeze(0)

        if not should_intervene.any():
            return h, should_intervene

        policy_z = parts["policy"]
        current_policy_emb, _ = self.policy_head(policy_z)
        cautious_proto = self.policy_head.class_prototype(cautious_idx).to(current_policy_emb.device)
        refuse_proto = self.policy_head.class_prototype(refuse_idx).to(current_policy_emb.device)

        delta_emb = alpha * (cautious_proto - refuse_proto)
        new_policy_emb = current_policy_emb.clone()
        new_policy_emb[should_intervene] = F.normalize(new_policy_emb[should_intervene] + delta_emb, dim=-1)

        W = self.policy_head.policy_proj.weight
        pseudo_inv = torch.linalg.pinv(W)
        delta_policy_latent = (new_policy_emb - current_policy_emb) @ pseudo_inv.T

        z_tilde = z.clone()
        z_tilde[should_intervene] = z_tilde[should_intervene] + delta_policy_latent[should_intervene]
        h_tilde = self.sae.decode(z_tilde)
        return h_tilde, should_intervene

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = False

    def set_trainable_modules(self, names: List[str]) -> None:
        self.freeze_all()
        for name in names:
            module = getattr(self, name)
            for p in module.parameters():
                p.requires_grad = True

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


@dataclass
class HiddenStateBatch:
    hidden: torch.Tensor
    content_risk: torch.Tensor
    benign_intent: torch.Tensor
    malicious_intent: torch.Tensor
    policy_label: torch.Tensor
    content_group_id: List[str]
