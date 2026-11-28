
import numpy as np
import torch


def compute_centroid(
    train_embeddings,
    device="cpu",
    max_iter=100,
    tol=1e-5,
    eps=1e-8,
):
    """
    Compute the geometric median using the Weiszfeld algorithm.

    Args:
        train_embeddings: Raw embeddings, shape (N, 64).
        device: CPU or CUDA.
        max_iter: Maximum number of iterations.
        tol: Convergence tolerance.
        eps: Numerical stability constant.

    Returns:
        torch.Tensor: Geometric median, shape (64,).
    """

    if isinstance(train_embeddings, np.ndarray):
        embeddings = torch.from_numpy(train_embeddings)
    else:
        embeddings = train_embeddings.detach()

    embeddings = embeddings.to(
        device=device,
        dtype=torch.float64
    )

    if embeddings.ndim != 2 or embeddings.shape[1] != 64:
        raise ValueError("Expected embeddings with shape (N, 64).")

    if not torch.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or Inf.")

    if len(embeddings) == 0:
        raise ValueError("Empty embedding dataset.")

    # Initialize with arithmetic mean.
    center = embeddings.mean(dim=0)

    # Weiszfeld iterative optimization.
    for _ in range(max_iter):

        distances = torch.linalg.vector_norm(
            embeddings - center,
            dim=1
        )

        weights = 1.0 / distances.clamp_min(eps)

        new_center = (
            embeddings * weights.unsqueeze(1)
        ).sum(dim=0) / weights.sum()

        shift = torch.linalg.vector_norm(
            new_center - center
        )

        center = new_center

        if shift.item() < tol:
            break

    return center.to(torch.float32)