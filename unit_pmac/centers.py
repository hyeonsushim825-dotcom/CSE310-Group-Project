"""Unit Direction Center and the label-free PMAC rule used in the reduced pilot."""
import hashlib

import numpy as np


def unit_rows(values):
    values = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def direction(vector):
    norm = np.linalg.norm(vector)
    if norm <= 1e-8:
        return None
    return vector / norm


def unit_direction_center(projections):
    """Direction of the mean of the individual unit projections, using every row."""
    center = direction(unit_rows(projections).mean(axis=0))
    if center is None:
        raise ValueError("Unit Direction Center is undefined: the mean direction is near zero.")
    return center


def hash_folds(x):
    rows = np.array(x, dtype="<f4", order="C", copy=True)
    rows[rows == 0] = 0  # Canonicalize negative zero before hashing.
    hashes = np.fromiter(
        (int.from_bytes(hashlib.blake2b(row.tobytes(), digest_size=8,
                                       person=b"clan-center-v1").digest(), "little")
         for row in rows),
        dtype=np.uint64, count=len(rows),
    )
    return hashes % 5 != 0, (hashes // 5) % 4


def paired_views(x, lead, rng):
    """Both views replace four columns, three with identical coordinates and noise."""
    rows = np.arange(len(x))
    draw = rng.random(x.shape)
    draw[rows, lead] = 2  # Exclude the lead feature from the four comparison columns.
    cols = np.argpartition(draw, 3, axis=1)[:, :4]
    alternate = cols[rows, rng.random((len(x), 4)).argmin(axis=1)]
    noise = rng.uniform(-1.7, 1.7, x.shape)
    sham = x.copy()
    sham[rows[:, None], cols] = noise[rows[:, None], cols]
    hit = sham.copy()
    hit[rows, alternate] = x[rows, alternate]
    hit[rows, lead] = noise[rows, lead]
    return hit, sham


def reliability_weights(x, lead):
    delta = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), 10_000):
        section = slice(start, start + 10_000)
        batch = x[section]
        anchors = unit_rows(batch)
        rng = np.random.default_rng(4200 + start // 10_000)
        difference = np.zeros(len(batch))
        for _ in range(8):
            hit, sham = paired_views(batch, lead[section], rng)
            difference += (anchors * (unit_rows(sham) - unit_rows(hit))).sum(axis=1) / 2
        delta[section] = difference / 8
    median = np.median(delta)
    scale = max(.02, 1.4826 * np.median(np.abs(delta - median)))
    return np.maximum(.25, 1 / (1 + np.maximum(0, delta - median) / scale))


def capped_direction(base, target):
    candidate = direction(target)
    if candidate is None:
        return base
    angle = np.deg2rad(15)
    similarity = np.clip(candidate @ base, -1., 1.)
    if similarity >= np.cos(angle):
        return candidate
    tangent = direction(candidate - similarity * base)
    if tangent is None:
        return base
    return np.cos(angle) * base + np.sin(angle) * tangent


def calibration_decision(original, augmented, blocks, base, candidate):
    gains = (original - augmented) @ (candidate - base)
    sizes = np.bincount(blocks.astype(np.intp), minlength=4)
    group_gains = [float(gains[blocks == i].mean()) if n else None
                   for i, n in enumerate(sizes)]
    tail_change = float(np.quantile(original @ candidate, .10) -
                        np.quantile(original @ base, .10))
    accepted = (sizes.min() >= 32 and sum(g is not None and g >= .005 for g in group_gains) >= 3
                and tail_change >= -.02)
    return {"accepted": bool(accepted), "block_sizes": sizes.tolist(),
            "block_gains": group_gains, "q10_change": tail_change}


def fit_pmac(x, projections, encode):
    """Use original training projections once. encode() maps perturbed scaled inputs to projections."""
    if x.shape[1] < 5:
        raise ValueError("PMAC needs at least five input columns for its paired masks.")
    fit, block = hash_folds(x)
    info = {"fit_rows": int(fit.sum()), "calibration_rows": int((~fit).sum())}
    if not fit.any() or fit.all():
        return {}, dict(info, status="unavailable", reason="empty fit or calibration split")
    positive_units = unit_rows(projections[fit])
    base = direction(positive_units.mean(axis=0))
    if base is None:
        return {}, dict(info, status="unavailable", reason="undefined fit-subset unit center")

    fit_x = x[fit].astype(np.float64)
    median = np.median(fit_x, axis=0)
    lead = np.abs(fit_x - median).argmax(axis=1)
    weights = reliability_weights(fit_x, lead)
    positive = np.average(positive_units, weights=weights, axis=0)
    negative_sum = np.zeros_like(base)
    denominator = 0.
    # Keep the pilot's logical RNG block independent of the encoder's GPU batch size.
    for start in range(0, len(fit_x), 1024):
        section = slice(start, start + 1024)
        rng = np.random.default_rng(24000 + start // 1024)
        weight = weights[section]
        for _ in range(2):
            hit, sham = paired_views(fit_x[section], lead[section], rng)
            negative_sum += (.1 * unit_rows(encode(hit)) +
                             .9 * weight[:, None] * unit_rows(encode(sham))).sum(axis=0)
            denominator += (.1 + .9 * weight).sum()
    candidate = capped_direction(base, positive - .25 * negative_sum / denominator)

    calibration = x[~fit].astype(np.float64)
    rng = np.random.default_rng(71042)
    mask = rng.random(calibration.shape) < .1
    augmented = np.where(mask, rng.uniform(-1.7, 1.7, calibration.shape), calibration)
    decision = calibration_decision(unit_rows(projections[~fit]), unit_rows(encode(augmented)),
                                    block[~fit], base, candidate)
    accepted = decision["accepted"]
    info.update(decision, status="accepted" if accepted else "fallback_to_unit_fit",
                candidate_angle_deg=float(np.rad2deg(np.arccos(np.clip(base @ candidate, -1., 1.)))))
    return {"unit_fit": base, "pmac": candidate if accepted else base}, info
