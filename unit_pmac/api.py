"""Functions imported by the shared Fixed-200k evaluator. Both return one float32 NumPy vector."""
from itertools import chain

import numpy as np
import torch

from .centers import fit_pmac, unit_direction_center as _unit_direction_center

__all__ = ["unit_direction_center", "pmac_center"]


def _matrix(values, name, columns):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu()
        if values.dtype == torch.bfloat16:
            values = values.float()
        values = values.numpy()
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != columns or len(array) == 0:
        raise ValueError(f"{name} must have shape (N, {columns}) with N > 0; got {array.shape}.")
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numeric values.")
    return array


def projection_batches(model, x, device, batch_size):
    for start in range(0, len(x), batch_size):
        # A writable CPU copy is needed for read-only memory-mapped test data.
        batch = np.array(x[start:start + batch_size], dtype=np.float32, order="C", copy=True)
        if not np.isfinite(batch).all():
            raise ValueError(f"Non-finite or overflowing input in the batch starting at {start}.")
        z = model(torch.from_numpy(batch).to(device))
        if z.ndim != 2 or z.shape[0] != len(batch) or not torch.isfinite(z).all():
            raise ValueError(f"Invalid model(x) projection in the batch starting at {start}.")
        yield start, z


@torch.inference_mode()
def encode_rows(model, x, device, batch_size, width):
    projections = np.empty((len(x), width), dtype=np.float32)
    for start, z in projection_batches(model, x, device, batch_size):
        if z.shape[1] != width:
            raise ValueError(f"Expected a model(x) projection of width {width}; got {z.shape[1]}.")
        projections[start:start + len(z)] = z.float().cpu().numpy()
    return projections


def unit_direction_center(embeddings) -> np.ndarray:
    """Fit on raw (N, 64) model(x) projections in NumPy or PyTorch."""
    z = _matrix(embeddings, "embeddings", 64)
    return _unit_direction_center(z).astype(np.float32)


@torch.inference_mode()
def pmac_center(embeddings, *, train_x, model, batch_size=1024) -> np.ndarray:
    """Return the selected (64,) PMAC center. train_x must match embeddings row for row.

    Pass the frozen PyTorch checkpoint model in evaluation mode. Only perturbed training
    inputs are projected here. The supplied original projections are reused.
    """
    z = _matrix(embeddings, "embeddings", 64)
    x = _matrix(train_x, "train_x", 39)
    if len(x) != len(z):
        raise ValueError("train_x and embeddings must have the same rows in the same order.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if model.training:
        raise ValueError("Use model.eval() both when extracting embeddings and when fitting PMAC.")
    reference = next(chain(model.parameters(), model.buffers()), None)
    device = reference.device if reference is not None else torch.device("cpu")

    def encode(batch):
        return encode_rows(model, batch, device, batch_size, z.shape[1])

    centers, info = fit_pmac(x, z, encode)
    if "pmac" not in centers:
        raise ValueError(f"PMAC center unavailable: {info['reason']}.")
    return centers["pmac"].astype(np.float32)
