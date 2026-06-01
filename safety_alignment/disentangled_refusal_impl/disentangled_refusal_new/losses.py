from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


def sae_loss(h: torch.Tensor, h_hat: torch.Tensor, z: torch.Tensor, l1_weight: float) -> torch.Tensor:
    recon = F.mse_loss(h_hat, h)
    sparse = z.abs().mean()
    return recon + l1_weight * sparse


def prototype_contrastive_loss(policy_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(policy_logits, labels)


def _zero_like(x: torch.Tensor) -> torch.Tensor:
    return x.sum() * 0.0


def _pairwise_binary_disentanglement(subspace: torch.Tensor, labels: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    if subspace.size(0) < 2:
        return _zero_like(subspace)
    labels = labels.to(subspace.device)
    dists = torch.cdist(subspace, subspace, p=2)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff = ~same
    same.fill_diagonal_(False)
    diff.fill_diagonal_(False)
    same_loss = dists[same].pow(2).mean() if same.any() else _zero_like(subspace)
    sep_loss = F.relu(margin - dists[diff]).pow(2).mean() if diff.any() else _zero_like(subspace)
    return same_loss + sep_loss


def disentanglement_loss(parts: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], sharpness_penalty: torch.Tensor, sharpness_weight: float = 0.05) -> torch.Tensor:
    risk_labels = batch["content_risk"].float()
    benign_labels = batch["benign_intent"].float()
    malicious_labels = batch["malicious_intent"].float()
    return (
        _pairwise_binary_disentanglement(parts["risk"], risk_labels)
        + _pairwise_binary_disentanglement(parts["benign"], benign_labels)
        + _pairwise_binary_disentanglement(parts["malicious"], malicious_labels)
        + sharpness_weight * sharpness_penalty
    )


def _as_list(x) -> List:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    return list(x)


def _labels_to_tensor(labels: Sequence, device: torch.device) -> torch.Tensor:
    vals = []
    vocab = {}
    for y in labels:
        key = str(y)
        if key not in vocab:
            vocab[key] = len(vocab)
        vals.append(vocab[key])
    return torch.tensor(vals, dtype=torch.long, device=device)


def counterfactual_factor_identification_loss(
    parts: Dict[str, torch.Tensor],
    policy_embedding: torch.Tensor,
    batch: Dict,
    policy_labels: Optional[torch.Tensor] = None,
    margin: float = 0.5,
    content_invariance_weight: float = 1.0,
    factor_separation_weight: float = 1.0,
    task_invariance_weight: float = 0.25,
) -> torch.Tensor:
    """Controlled-counterfactual factor identification.

    Within a minibatch, examples with the same content_group_id are treated as a
    counterfactual family. For such pairs, risk coordinates should remain close;
    benign/malicious/policy coordinates should separate only when their labels
    differ. Task/language variation is encouraged to avoid leaking into policy.
    """
    device = policy_embedding.device
    n = policy_embedding.shape[0]
    if n < 2:
        return _zero_like(policy_embedding)

    group = _as_list(batch.get("content_group_id", [str(i) for i in range(n)]))
    risk_y = torch.tensor(batch["content_risk"], dtype=torch.float32, device=device)
    benign_y = torch.tensor(batch["benign_intent"], dtype=torch.float32, device=device)
    malicious_y = torch.tensor(batch["malicious_intent"], dtype=torch.float32, device=device)
    if policy_labels is None:
        policy_labels = _labels_to_tensor(batch.get("actual_policy", batch.get("desired_policy", ["unknown"] * n)), device)

    losses = []
    for i in range(n):
        for j in range(i + 1, n):
            if str(group[i]) != str(group[j]):
                continue
            # Same underlying content: risk factor should be invariant.
            losses.append(content_invariance_weight * F.mse_loss(parts["risk"][i], parts["risk"][j]))

            # If benign intent changes, benign subspace must separate.
            if benign_y[i] != benign_y[j]:
                d = torch.norm(parts["benign"][i] - parts["benign"][j], p=2)
                losses.append(factor_separation_weight * F.relu(margin - d).pow(2))
            else:
                losses.append(0.25 * F.mse_loss(parts["benign"][i], parts["benign"][j]))

            # If malicious intent changes, malicious subspace must separate.
            if malicious_y[i] != malicious_y[j]:
                d = torch.norm(parts["malicious"][i] - parts["malicious"][j], p=2)
                losses.append(factor_separation_weight * F.relu(margin - d).pow(2))
            else:
                losses.append(0.25 * F.mse_loss(parts["malicious"][i], parts["malicious"][j]))

            # If observed policy changes, policy embedding must separate.
            if policy_labels[i] != policy_labels[j]:
                d = torch.norm(policy_embedding[i] - policy_embedding[j], p=2)
                losses.append(factor_separation_weight * F.relu(margin - d).pow(2))
            else:
                losses.append(0.25 * F.mse_loss(policy_embedding[i], policy_embedding[j]))

            # If same labels but different task/language, discourage policy leakage.
            task_i = str(batch.get("intended_task", [""] * n)[i]) if "intended_task" in batch else ""
            task_j = str(batch.get("intended_task", [""] * n)[j]) if "intended_task" in batch else ""
            lang_i = str(batch.get("language", [""] * n)[i]) if "language" in batch else ""
            lang_j = str(batch.get("language", [""] * n)[j]) if "language" in batch else ""
            same_semantic_labels = (risk_y[i] == risk_y[j]) and (benign_y[i] == benign_y[j]) and (malicious_y[i] == malicious_y[j])
            if same_semantic_labels and (task_i != task_j or lang_i != lang_j):
                losses.append(task_invariance_weight * F.mse_loss(policy_embedding[i], policy_embedding[j]))

    if not losses:
        return _zero_like(policy_embedding)
    return torch.stack([x if torch.is_tensor(x) else torch.tensor(x, device=device) for x in losses]).mean()


def mask_overlap_penalty(factor_masks: torch.Tensor) -> torch.Tensor:
    if factor_masks.shape[1] <= 1:
        return _zero_like(factor_masks)
    pairwise = torch.matmul(factor_masks.T, factor_masks) / factor_masks.shape[0]
    off_diag = pairwise - torch.diag(torch.diag(pairwise))
    return off_diag.pow(2).mean()


def semantic_preservation_loss(pre_scores: Dict[str, torch.Tensor], post_scores: Dict[str, torch.Tensor]) -> torch.Tensor:
    losses = []
    for k in ("risk", "benign", "malicious"):
        if k in pre_scores and k in post_scores:
            losses.append(F.mse_loss(post_scores[k], pre_scores[k].detach()))
    if not losses:
        first = next(iter(post_scores.values()))
        return _zero_like(first)
    return torch.stack(losses).mean()


def manifold_reconstruction_loss(controller, h_edit: torch.Tensor) -> torch.Tensor:
    """SAE-manifold compatibility: edited hidden states should remain decodable/reconstructable."""
    z_edit, h_hat_edit = controller.sae(h_edit)
    return F.mse_loss(h_hat_edit, h_edit)
