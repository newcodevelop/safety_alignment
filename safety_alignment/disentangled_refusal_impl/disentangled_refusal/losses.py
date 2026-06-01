from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def sae_loss(h: torch.Tensor, h_hat: torch.Tensor, z: torch.Tensor, l1_weight: float) -> torch.Tensor:
    recon = F.mse_loss(h_hat, h)
    sparse = z.abs().mean()
    return recon + l1_weight * sparse


def _pairwise_binary_disentanglement(subspace: torch.Tensor, labels: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """Within-label closeness + between-label margin separation.

    This keeps the implementation minimal while still preventing collapse.
    """
    if subspace.size(0) < 2:
        return torch.tensor(0.0, device=subspace.device)

    dists = torch.cdist(subspace, subspace, p=2)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff = ~same
    same.fill_diagonal_(False)
    diff.fill_diagonal_(False)

    same_loss = dists[same].pow(2).mean() if same.any() else torch.tensor(0.0, device=subspace.device)
    sep_loss = F.relu(margin - dists[diff]).pow(2).mean() if diff.any() else torch.tensor(0.0, device=subspace.device)
    return same_loss + sep_loss


def disentanglement_loss(parts: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], sharpness_penalty: torch.Tensor, sharpness_weight: float = 0.05) -> torch.Tensor:
    risk_labels = batch["content_risk"].float()
    benign_labels = batch["benign_intent"].float()
    malicious_labels = batch["malicious_intent"].float()

    risk_sub = parts["risk"]
    benign_sub = parts["benign"]
    malicious_sub = parts["malicious"]

    risk_loss = _pairwise_binary_disentanglement(risk_sub, risk_labels)
    benign_loss = _pairwise_binary_disentanglement(benign_sub, benign_labels)
    malicious_loss = _pairwise_binary_disentanglement(malicious_sub, malicious_labels)
    return risk_loss + benign_loss + malicious_loss + sharpness_weight * sharpness_penalty


def prototype_contrastive_loss(policy_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(policy_logits, labels)
