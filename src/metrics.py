"""Binary relevance metrics are undefined (NaN) without positives.
Score comparisons use aligned document columns and original in row zero.
"""

import numpy as np
import torch
from scipy.stats import kendalltau


def reciprocal_rank_at_k(ranked_labels: torch.Tensor, k: int = 10) -> torch.Tensor:
    ranks = torch.argmax(ranked_labels, dim=1) + 1
    rr = 1 / ranks
    rr[ranks > k] = 0
    rr[~ranked_labels.bool().any(dim=1)] = torch.nan
    return rr


def recall_at_k(ranked_labels: torch.Tensor, k: int = 5) -> torch.Tensor:
    return ranked_labels[:, :k].sum(dim=1) / ranked_labels.sum(dim=1)


def ndcg_at_k(ranked_labels: torch.Tensor, k: int = 10) -> torch.Tensor:
    indices = torch.arange(ranked_labels.shape[1], device=ranked_labels.device) + 1
    valid = indices <= k
    discounts = torch.log2(indices + 1)
    dcg = (ranked_labels / discounts)[:, valid].sum(dim=1)
    sorted_labels = torch.sort(ranked_labels, descending=True).values
    ideal_dcg = (sorted_labels / discounts)[:, valid].sum(dim=1)
    return dcg / ideal_dcg


def top1_flip(scores: torch.Tensor) -> torch.Tensor:
    top_indices = torch.argmax(scores, dim=1)
    return top_indices != top_indices[0]


def kendall_tau_b(scores: torch.Tensor) -> torch.Tensor:
    scores_np = scores.detach().cpu().numpy()
    taus = [kendalltau(scores_np[0], row, variant="b").statistic for row in scores_np]
    return torch.tensor(taus, device=scores.device)


def score_stability(scores: torch.Tensor) -> dict[str, torch.Tensor]:
    delta = scores - scores[0]
    return {
        "mae_score": delta.abs().mean(dim=1),
        "mean_signed_change": delta.mean(dim=1),
    }


def score_change_by_label(
    scores: torch.Tensor, labels: torch.Tensor
) -> dict[str, torch.Tensor]:
    delta = scores - scores[0]
    return {
        "positive_change": delta[:, labels == 1].mean(dim=1),
        "negative_change": delta[:, labels == 0].mean(dim=1),
    }


def max_score_shift(scores: torch.Tensor) -> dict[str, torch.Tensor]:
    max_scores = scores.max(dim=1).values
    return {"max_score": max_scores, "max_score_shift": max_scores - max_scores[0]}


def false_positive_analysis(
    original_scores: np.ndarray, perturbed_scores: np.ndarray, threshold: float
) -> dict:

    if original_scores.ndim != 1 or original_scores.shape != perturbed_scores.shape:
        raise ValueError("Expected paired query-level score vectors")
    original_fp = original_scores >= threshold
    perturbed_fp = perturbed_scores >= threshold
    original_fpr = np.mean(original_fp)
    perturbed_fpr = np.mean(perturbed_fp)
    delta_fpr = perturbed_fpr - original_fpr
    new_fp = np.sum(~original_fp & perturbed_fp)
    removed_fp = np.sum(original_fp & ~perturbed_fp)

    return {
        "original_fpr": original_fpr,
        "perturbed_fpr": perturbed_fpr,
        "delta_fpr": delta_fpr,
        "new_fp": new_fp,
        "removed_fp": removed_fp,
    }
