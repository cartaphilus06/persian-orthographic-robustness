import pandas as pd
import torch

from . import metrics
from .perturbations import VARIANTS, generate_query_variants


def _index(cache: tuple[list[str], torch.Tensor]):
    texts, embeddings = cache

    if embeddings.ndim != 2 or len(texts) != embeddings.shape[0]:
        raise ValueError("Text and embedding counts do not match.")

    if not torch.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values")

    lookup = {text: i for i, text in enumerate(texts)}

    if len(lookup) != len(texts):
        raise ValueError("Duplicate texts in embedding cache.")

    return lookup, embeddings


def ordered_candidates(row):
    """Sort passage/label pairs together so stable ties use lexical document ID."""
    pairs = [
        (passage, label)
        for key, label in (("positive_passages", 1), ("negative_passages", 0))
        for passage in row[key]
    ]
    ids = [str(p["docid"]) for p, _ in pairs]
    if not pairs or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty candidates with unique document IDs")
    pairs.sort(key=lambda pair: str(pair[0]["docid"]))
    passages, labels = zip(*pairs)
    return list(passages), list(labels)


def _measure(
    scores: torch.Tensor, labels: torch.Tensor, ranked_labels: torch.Tensor
) -> dict:

    results = {
        "top1_flip": metrics.top1_flip(scores),
        "kendall_tau": metrics.kendall_tau_b(scores),
        **metrics.score_stability(scores),
        **metrics.max_score_shift(scores),
    }

    if labels.any():
        results.update(metrics.score_change_by_label(scores, labels))

        results.update(
            {
                "rr@10": metrics.reciprocal_rank_at_k(ranked_labels, 10),
                "recall@5": metrics.recall_at_k(ranked_labels, 5),
                "ndcg@10": metrics.ndcg_at_k(ranked_labels, 10),
            }
        )

        for key in ("rr@10", "recall@5", "ndcg@10"):
            results[f"delta_{key}"] = results[key] - results[key][0]

    else:
        results["positive_change"] = torch.full_like(
            results["mean_signed_change"], float("nan")
        )
        results["negative_change"] = results["mean_signed_change"]

    return results


@torch.inference_mode()
def evaluate_dataset(
    relevant,
    non_relevant,
    query_cache: tuple[list[str], torch.Tensor],
    passage_cache: tuple[list[str], torch.Tensor],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank cached candidates per query and return variant and passage rows."""
    query_to_idx, query_embeddings = _index(query_cache)
    passage_to_idx, passage_embeddings = _index(passage_cache)

    if query_embeddings.shape[1] != passage_embeddings.shape[1]:
        raise ValueError("Query and passage embedding dimensions differ")

    evaluations = []
    pairs = []

    for split, dataset in (("relevant", relevant), ("non_relevant", non_relevant)):
        for idx, row in enumerate(dataset):
            variants = generate_query_variants(row["query"])

            passages, label_values = ordered_candidates(row)
            n_positive = sum(label_values)
            if bool(n_positive) != (split == "relevant"):
                raise ValueError(f"Inconsistent labels in {split} row {idx}")
            labels = torch.tensor(label_values, device=query_embeddings.device)
            query_indices = [query_to_idx[variants[name]] for name in VARIANTS]
            query_vectors = query_embeddings[query_indices]
            passage_indices = [passage_to_idx[p["text"]] for p in passages]
            passage_vectors = passage_embeddings[passage_indices]

            scores = query_vectors @ passage_vectors.T

            order = scores.argsort(dim=1, descending=True, stable=True)

            ranked_labels = labels[order]

            results = _measure(scores, labels, ranked_labels)
            embedding_similarities = query_vectors @ query_vectors[0]

            original = variants["original"]

            for v, name in enumerate(VARIANTS):
                perturbed = variants[name]

                n_changed = sum(
                    a != b for a, b in zip(original, perturbed, strict=True)
                )

                evaluations.append(
                    {
                        "split": split,
                        "row_idx": idx,
                        "query_id": row.get("query_id", idx),
                        "variant": name,
                        "affected": original != perturbed,
                        "n_changed": n_changed,
                        "n_candidates": len(passages),
                        "n_positive": n_positive,
                        "embedding_similarity": embedding_similarities[v].item(),
                        "top1_docid": passages[order[v, 0].item()]["docid"],
                        **{key: value[v].item() for key, value in results.items()},
                    }
                )

                for rank, j in enumerate(order[v].tolist(), start=1):
                    pairs.append(
                        {
                            "split": split,
                            "row_idx": idx,
                            "variant": name,
                            "docid": passages[j]["docid"],
                            "label": labels[j].item(),
                            "rank": rank,
                            "score": scores[v, j].item(),
                        }
                    )

    return pd.DataFrame(evaluations), pd.DataFrame(pairs)


def summarize_relevant(
    evaluations: pd.DataFrame, affected_only: bool = True
) -> pd.DataFrame:

    rows = evaluations[evaluations["split"] == "relevant"]

    if affected_only:
        rows = rows[rows["affected"]]

    return rows.groupby("variant", sort=False).agg(
        n=("row_idx", "size"),
        ndcg10=("ndcg@10", "mean"),
        delta_ndcg10=("delta_ndcg@10", "mean"),
        mrr10=("rr@10", "mean"),
        delta_mrr10=("delta_rr@10", "mean"),
        recall5=("recall@5", "mean"),
        delta_recall5=("delta_recall@5", "mean"),
        flip_rate=("top1_flip", "mean"),
        mean_tau=("kendall_tau", "mean"),
        mae_score=("mae_score", "mean"),
        embedding_similarity=("embedding_similarity", "mean"),
    )
