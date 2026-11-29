import numpy as np
import torch


def compute_centroid(train_embeddings, trim_ratio=0.05):
    """
    Compute the Angular Trimmed Centroid.

    Args:
        train_embeddings: Raw embeddings, shape (N, 64).
        trim_ratio: Fraction of embeddings to exclude.

    Returns:
        np.ndarray: Final centroid, shape (64,).
    """

    if isinstance(train_embeddings, torch.Tensor):
        train_embeddings = train_embeddings.detach().cpu().numpy()

    embeddings = np.asarray(train_embeddings, dtype=np.float64)

    if embeddings.ndim != 2 or embeddings.shape[1] != 64:
        raise ValueError("Expected embeddings with shape (N, 64).")

    if len(embeddings) == 0:
        raise ValueError("Empty embedding dataset.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or Inf.")

    if not 0 <= trim_ratio < 1:
        raise ValueError("Trim ratio must be between 0 and 1 (exclusive of 1).")

    # Normalize each embedding.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit_embeddings = embeddings / np.maximum(norms, 1e-12)

    # Calculate the initial centroid.
    initial_center = unit_embeddings.mean(axis=0)
    center_norm = np.linalg.norm(initial_center)

    if center_norm <= 1e-8:
        raise ValueError("Initial centroid is near zero.")

    initial_center = initial_center / center_norm

    # Calculate cosine distances from the initial centroid.
    distances = 1 - np.clip(unit_embeddings @ initial_center, -1, 1)

    # Exclude embeddings with the largest distances.
    n_remove = int(len(embeddings) * trim_ratio)
    n_keep = len(embeddings) - n_remove

    sorted_indices = np.argsort(distances, kind="stable")
    kept_indices = sorted_indices[:n_keep]
    kept_embeddings = unit_embeddings[kept_indices]

    # Calculate the final centroid.
    centroid = kept_embeddings.mean(axis=0)
    centroid_norm = np.linalg.norm(centroid)

    if centroid_norm <= 1e-8:
        raise ValueError("Final centroid is near zero.")

    centroid = centroid / centroid_norm

    return centroid.astype(np.float32)