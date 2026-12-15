"""Paper-direction reverse self-contrastive steering loss."""
import torch
import torch.nn.functional as F


def calculate_steer_loss(
    unlearn_attn,
    synonym_attn,
    irr_attn_lst,
    temperature=0.07,
    method="mean",
):
    if method != "mean":
        raise ValueError(f"Unsupported steering method: {method}")
    if not irr_attn_lst:
        raise ValueError("irr_attn_lst must contain at least one tensor")

    center = F.normalize(unlearn_attn.mean(1), p=2, dim=1)
    synonym = F.normalize(synonym_attn.mean(1), p=2, dim=1)
    irrelevant = torch.stack(
        [
            F.normalize(item.mean(1), p=2, dim=1)
            for item in irr_attn_lst
        ],
        dim=1,
    )
    synonym_logit = (center * synonym).sum(dim=-1) / temperature
    irrelevant_logits = torch.einsum(
        "bc,bkc->bk",
        center,
        irrelevant,
    ) / temperature
    # Follow the paper's stated objective: push center away from synonym and
    # toward the irrelevant-concept feature region.
    return torch.mean(
        synonym_logit - torch.logsumexp(irrelevant_logits, dim=1)
    )


def reverse_self_contrastive_loss(
    unlearn_feature,
    synonym_feature,
    irrelevant_features,
    temperature,
):
    return calculate_steer_loss(
        unlearn_feature.unsqueeze(1),
        synonym_feature.unsqueeze(1),
        [feature.unsqueeze(1) for feature in irrelevant_features],
        temperature=temperature,
    )
