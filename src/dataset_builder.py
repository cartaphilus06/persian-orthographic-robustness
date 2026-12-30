from collections.abc import Iterable, Mapping, Sequence

from .perturbations import TRANSFORMATIONS, generate_query_variants


def build_query_variants(
    queries: Iterable[str],
) -> tuple[dict[str, list[str]], dict[str, list[int]]]:
    """Keep row order and record only the indices changed by each transform."""
    originals = list(queries)
    variants = {"original": originals}
    changed_indices = {}

    for name, transform in TRANSFORMATIONS.items():
        modified = [transform(query) for query in originals]
        variants[name] = modified
        changed_indices[name] = [
            i for i, query in enumerate(modified) if query != originals[i]
        ]

    return variants, changed_indices


def build_experimental_dataset(
    dataset, perturbed_queries: Mapping[str, Sequence[str]], split_type: str
) -> list[dict]:
    """Pair each row with its transformed queries and unchanged passages."""
    if any(len(queries) != len(dataset) for queries in perturbed_queries.values()):
        raise ValueError("Query count does not match dataset size")

    if set(perturbed_queries) != {"original", *TRANSFORMATIONS}:
        raise ValueError("Expected original and all three query variants")

    samples = []
    for i, row in enumerate(dataset):
        expected = generate_query_variants(row["query"])
        if any(perturbed_queries[name][i] != text for name, text in expected.items()):
            raise ValueError(f"Misaligned query variants at row {i}")
        variants = {name: perturbed_queries[name][i] for name in TRANSFORMATIONS}
        samples.append(
            {
                "query_id": row["query_id"],
                "original_query": row["query"],
                "variants": variants,
                "positive_passages": row["positive_passages"],
                "negative_passages": row["negative_passages"],
                "split_type": split_type,
            }
        )

    return samples
