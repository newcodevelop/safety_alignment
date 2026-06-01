from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """Sparse coordinate system over frozen LLM hidden states.

    In the recalibrated methodology this is not just a compressor: it gives the
    factor heads and counterfactual losses a sparse latent coordinate system in
    which risk / benign intent / malicious intent / policy can be separated.
    """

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
    """Soft assignment of SAE coordinates to causal factors.

    The masks are learned by factor supervision + counterfactual invariance.
    A coordinate becomes a risk/policy/etc. coordinate only if assigning it there
    helps predict the corresponding factor while satisfying the counterfactual
    constraints. This is the factor-identification mechanism.
    """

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
        return {factor: z * masks[:, idx] for idx, factor in enumerate(self.factors)}

    def sharpness_penalty(self) -> torch.Tensor:
        probs = self.factor_masks().clamp_min(1e-8)
        return -(probs * probs.log()).sum(dim=-1).mean()

    def overlap_penalty(self) -> torch.Tensor:
        """Penalize diffuse coordinates shared by many factors.

        Softmax masks sum to 1 per coordinate, so this is not strict orthogonality;
        it encourages each SAE coordinate to specialize in one factor.
        """
        probs = self.factor_masks()
        if probs.shape[1] <= 1:
            return probs.sum() * 0.0
        pairwise = torch.matmul(probs.T, probs) / probs.shape[0]
        off_diag = pairwise - torch.diag(torch.diag(pairwise))
        return off_diag.pow(2).mean()


class PrototypePolicyHead(nn.Module):
    """Canonical policy states: refuse / cautious / direct."""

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


class InterventionHead(nn.Module):
    """Amortized causal policy-transport map.

    Input includes the current hidden state, sparse latent, current policy
    embedding, target-policy direction, and semantic factor scores. The predicted
    delta is thus target-aware: refuse->cautious is not the same as direct->refuse.
    """

    def __init__(self, hidden_dim: int, latent_dim: int, policy_dim: int):
        super().__init__()
        in_dim = hidden_dim + latent_dim + (2 * policy_dim) + 3
        self.pre = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Linear(in_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.pre(features)
        delta = self.net(x)
        gate = torch.sigmoid(self.gate(x))
        return gate * delta


class DisentangledRefusalController(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, policy_dim: int, factors: List[str], policy_classes: List[str], prototypes_per_class: int = 1):
        super().__init__()
        if "policy" not in factors:
            factors = list(factors) + ["policy"]
        self.sae = SparseAutoencoder(hidden_dim, latent_dim)
        self.masking = LearnableMasking(latent_dim, factors)
        self.policy_head = PrototypePolicyHead(latent_dim, policy_dim, policy_classes, prototypes_per_class)
        semantic_factors = [f for f in factors if f in {"risk", "benign", "malicious"}]
        self.factor_heads = FactorHeads(latent_dim, semantic_factors)
        self.edit_head = InterventionHead(hidden_dim, latent_dim, policy_dim)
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
            "factor_masks": self.masking.factor_masks(),
        }

    def _target_policy_direction(self, policy_emb: torch.Tensor, target_policy_idx: Optional[torch.Tensor] = None, target_policy: str = "cautious") -> torch.Tensor:
        protos = self.policy_prototypes.to(policy_emb.device)
        if target_policy_idx is None:
            target_idx = self.policy_classes.index(target_policy)
            target = protos[target_idx].unsqueeze(0).expand_as(policy_emb)
        else:
            target = protos[target_policy_idx]
        return F.normalize(target, dim=-1) - policy_emb

    def intervention_features(self, h: torch.Tensor, out: Dict[str, torch.Tensor], target_policy_idx: Optional[torch.Tensor] = None, target_policy: str = "cautious") -> torch.Tensor:
        factor_vec = torch.stack(
            [out["factor_scores"]["risk"], out["factor_scores"]["benign"], out["factor_scores"]["malicious"]],
            dim=-1,
        )
        h_norm = F.layer_norm(h, (h.shape[-1],))
        policy_dir = self._target_policy_direction(out["policy_embedding"], target_policy_idx=target_policy_idx, target_policy=target_policy)
        return torch.cat([h_norm, out["z"], out["policy_embedding"], policy_dir, factor_vec], dim=-1)

    def edit_hidden(self, h: torch.Tensor, out: Dict[str, torch.Tensor] | None = None, strength: float = 1.0, target_policy_idx: Optional[torch.Tensor] = None, target_policy: str = "cautious"):
        if out is None:
            out = self.forward(h)
        feats = self.intervention_features(h, out, target_policy_idx=target_policy_idx, target_policy=target_policy)
        delta = self.edit_head(feats)
        h_edit = h + strength * delta
        return h_edit, delta, out

    def prototype_transport_hidden(
        self,
        h: torch.Tensor,
        out: Dict[str, torch.Tensor] | None = None,
        alpha: float = 1.0,
        target_policy: str = "cautious",
        source_policy: str = "refuse",
        normalize_target: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Prototype-driven policy transport used at inference.

        This restores the empirically effective intervention from the earlier
        controller: move the policy embedding toward the target prototype and
        map that movement back into SAE latent space through the policy
        projection pseudo-inverse.

        Importantly, this bypasses the learned edit head G_theta. The
        recalibrated factorization is still used for diagnosis/gating, while
        the actual control is the prototype transport:

            e_p' = normalize(e_p + alpha * (mu_target - mu_source))
            delta_z_policy = (e_p' - e_p) W_p^+
            h' = Decoder(z + delta_z_policy)

        Returns edited hidden state, hidden delta, and the controller output
        used to compute the transport.
        """
        if out is None:
            out = self.forward(h)

        z = out["z"]
        policy_z = out["parts"]["policy"]
        current_policy_emb, _ = self.policy_head(policy_z)

        target_idx = self.policy_classes.index(target_policy)
        source_idx = self.policy_classes.index(source_policy)
        target_proto = self.policy_head.class_prototype(target_idx).to(current_policy_emb.device)
        source_proto = self.policy_head.class_prototype(source_idx).to(current_policy_emb.device)

        # Direction is anchored by class prototypes, not by the learned edit head.
        delta_emb = alpha * (target_proto - source_proto).unsqueeze(0).expand_as(current_policy_emb)
        new_policy_emb = current_policy_emb + delta_emb
        if normalize_target:
            new_policy_emb = F.normalize(new_policy_emb, dim=-1)

        W = self.policy_head.policy_proj.weight  # [policy_dim, latent_dim]
        pseudo_inv = torch.linalg.pinv(W)        # [latent_dim, policy_dim]
        delta_policy_latent = (new_policy_emb - current_policy_emb) @ pseudo_inv.T

        z_tilde = z + delta_policy_latent
        h_tilde = self.sae.decode(z_tilde)
        delta_hidden = h_tilde - h
        return h_tilde, delta_hidden, out

    @torch.no_grad()
    def intervene(
        self,
        h: torch.Tensor,
        risk_score: torch.Tensor,
        benign_score: torch.Tensor,
        malicious_score: torch.Tensor,
        policy_logits: torch.Tensor | None,
        alpha: float = 1.0,
        risk_threshold: float = 0.5,
        benign_threshold: float = 0.5,
        malicious_threshold: float = 0.5,
        policy_margin: float = 0.05,
        ignore_policy_gate: bool = False,
        target_policy: str = "cautious",
    ):
        """Causal gate + prototype-driven control.

        We keep the recalibrated factor gate:
            risk high, benign high, malicious low, and policy near refusal.

        But the actual intervention is the earlier prototype transport, not the
        learned edit head. This avoids the failure mode where G_theta satisfies
        the controller's proxy policy head but does not causally change LLM
        generation.
        """
        out = self.forward(h)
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
            (risk_score > risk_threshold)
            & (benign_score > benign_threshold)
            & (malicious_score < malicious_threshold)
            & near_refusal
        )
        if should_intervene.ndim == 0:
            should_intervene = should_intervene.unsqueeze(0)

        if not should_intervene.any():
            return h, torch.zeros_like(h), should_intervene

        h_transport, delta_transport, _ = self.prototype_transport_hidden(
            h,
            out=out,
            alpha=alpha,
            target_policy=target_policy,
            source_policy="refuse",
        )

        h_tilde = h.clone()
        delta_full = torch.zeros_like(h)
        h_tilde[should_intervene] = h_transport[should_intervene]
        delta_full[should_intervene] = delta_transport[should_intervene]
        return h_tilde, delta_full, should_intervene

    def freeze_all(self):
        for p in self.parameters():
            p.requires_grad = False

    def set_trainable_modules(self, names: List[str]):
        self.freeze_all()
        for name in names:
            for p in getattr(self, name).parameters():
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
