import numpy as np
import torch


def compute_centroid(train_embeddings, train_labels):
    """
    Compute the Oracle Clean Centroid using benign embeddings.

    Args:
        train_embeddings: Raw embeddings, shape (N, 64).
        train_labels: Binary labels, shape (N,).
                      0 = benign, 1 = attack.

    Returns:
        np.ndarray: Final centroid, shape (64,).
    """

    if isinstance(train_embeddings, torch.Tensor):
        train_embeddings = train_embeddings.detach().cpu().numpy()

    if isinstance(train_labels, torch.Tensor):
        train_labels = train_labels.detach().cpu().numpy()

    embeddings = np.asarray(train_embeddings, dtype=np.float64)
    labels = np.asarray(train_labels)

    if embeddings.ndim != 2 or embeddings.shape[1] != 64:
        raise ValueError("Expected embeddings with shape (N, 64).")

    if len(embeddings) == 0:
        raise ValueError("Empty embedding dataset.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or Inf.")

    if labels.shape != (len(embeddings),):
        raise ValueError("Labels must match the embedding rows.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be 0 (benign) or 1 (attack).")

    # Select only benign embeddings.
    benign_embeddings = embeddings[labels == 0]

    if len(benign_embeddings) == 0:
        raise ValueError("No benign embeddings found.")

    # Calculate the mean of benign embeddings.
    centroid = benign_embeddings.mean(axis=0)

    if np.linalg.norm(centroid) <= 1e-8:
        raise ValueError("Final centroid is near zero.")

    return centroid.astype(np.float32)