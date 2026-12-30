from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@torch.inference_mode()
def encode_texts(
    model: SentenceTransformer, texts: list[str], prompt_name: str, batch_size: int = 8
) -> torch.Tensor:
    """Encode a batch of texts and return normalized float32 vectors on CPU."""
    embeddings = model.encode(
        texts,
        prompt_name=prompt_name,
        batch_size=batch_size,
        convert_to_tensor=True,
        show_progress_bar=True,
    )

    embeddings = F.normalize(embeddings.float(), dim=1)
    return embeddings.cpu()


def save_embeddings(texts: list[str], embeddings: torch.Tensor, path: Path) -> None:

    if len(texts) != embeddings.shape[0]:
        raise ValueError("Text and embedding counts do not match.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save({"texts": texts, "embeddings": embeddings}, stream)


def load_embeddings(path: Path) -> tuple[list[str], torch.Tensor]:

    data = torch.load(path, map_location="cpu", weights_only=True)
    return data["texts"], data["embeddings"]


def load_or_encode(
    model: SentenceTransformer | None,
    texts: list[str],
    path: Path,
    prompt_name: str,
    batch_size: int,
) -> torch.Tensor:
    """Reuse an ordered cache, refusing to overwrite mismatched entries."""
    if path.exists():
        cached_texts, embeddings = load_embeddings(path)
        if cached_texts != texts or embeddings.shape[0] != len(texts):
            raise ValueError(f"Embedding cache does not match requested texts: {path}")
        return embeddings

    if model is None:
        raise FileNotFoundError(f"Cache required for offline evaluation: {path}")

    embeddings = encode_texts(model, texts, prompt_name, batch_size)
    save_embeddings(texts, embeddings, path)
    return embeddings
