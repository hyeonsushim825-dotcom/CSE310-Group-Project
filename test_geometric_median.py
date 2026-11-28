
import numpy as np
import torch

from geometric_median.median import compute_centroid

np.random.seed(42)

# Generate benign embeddings
benign = np.random.randn(1000, 64).astype(np.float32)

# Generate 5% extreme outliers
outliers = (
    np.random.randn(50, 64) * 0.5 + 8.0
).astype(np.float32)

# Combine datasets
contaminated = np.concatenate(
    [benign, outliers], axis=0
)

# Calculate centroids
true_center = torch.tensor(benign.mean(axis=0))

mean_center = torch.tensor(
    contaminated.mean(axis=0)
)

geometric_center = compute_centroid(contaminated)

# Compare distances from the true benign center
mean_error = torch.linalg.vector_norm(
    mean_center - true_center
).item()

geometric_error = torch.linalg.vector_norm(
    geometric_center - true_center
).item()

print("=== Robustness Test ===")
print(f"Samples: {len(contaminated)}")
print(f"Contamination: 5%")
print(f"Mean error: {mean_error:.6f}")
print(f"Geometric Median error: {geometric_error:.6f}")

print(
    "Better method:",
    "Geometric Median"
    if geometric_error < mean_error
    else "Mean"
)
