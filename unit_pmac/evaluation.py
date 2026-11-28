"""Threshold-free CICIoT evaluation, using the notebook's labels and definitions."""
import csv

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


# Names recorded before this comparison in both historical 5% filtered runs.
PREVIOUSLY_INVERTED = {
    "DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood", "DDoS-ICMP_Flood",
    "DDoS-ICMP_Fragmentation", "DDoS-PSHACK_FLOOD", "DDoS-RSTFINFLOOD",
    "DDoS-SYN_Flood", "DDoS-SlowLoris", "DDoS-SynonymousIP_Flood", "DDoS-TCP_Flood",
    "DDoS-UDP_Flood", "DDoS-UDP_Fragmentation", "DoS-HTTP_Flood", "DoS-SYN_Flood",
    "DoS-TCP_Flood", "DoS-UDP_Flood", "Mirai-greeth_flood", "Mirai-greip_flood",
    "Mirai-udpplain",
}


def load_labels(label_path, type_path, n):
    y = np.load(label_path, mmap_mode="r", allow_pickle=False)
    types = np.load(type_path, mmap_mode="r", allow_pickle=False)
    if y.shape != (n,) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected one binary label for each test row and both classes.")
    if types.shape != (n,) or types.dtype.kind not in "US":
        raise ValueError("Expected one string attack type for each test row.")

    # Encode a block at a time: the original type strings occupy hundreds of MB.
    ids = {}
    codes = np.empty(n, dtype=np.int32)
    for start in range(0, n, 100_000):
        section = slice(start, start + 100_000)
        names, inverse = np.unique(types[section], return_inverse=True)
        local = [ids.setdefault(name, len(ids)) for name in names.astype(str).tolist()]
        codes[section] = np.asarray(local, dtype=np.int32)[inverse]
    if any(not name.strip() for name in ids):
        raise ValueError("Empty attack type in test data.")
    y = y.astype(np.uint8, copy=False)
    if np.intersect1d(np.unique(codes[y == 0]), np.unique(codes[y == 1])).size:
        raise ValueError("An attack type occurs in both benign and attack rows.")
    return y, codes, list(ids)


def summarize_scores(y, codes, names, scores):
    """Each attack type is ranked against ALL benign rows. Score ties count as 1/2."""
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite anomaly score for each test row.")
    precision, recall, _ = precision_recall_curve(y, scores)
    overall = {"overall_auroc": float(roc_auc_score(y, scores)),
               "average_precision": float(average_precision_score(y, scores)),
               "pr_auc_trapezoid": float(auc(recall, precision))}
    benign = np.sort(scores[y == 0])
    counts = np.zeros(len(names), dtype=np.int64)
    twice_wins = np.zeros(len(names), dtype=np.float64)
    for start in range(0, len(y), 100_000):
        section = slice(start, start + 100_000)
        attacks = y[section] == 1
        attack_scores = scores[section][attacks]
        type_ids = codes[section][attacks]
        left = np.searchsorted(benign, attack_scores, side="left")
        right = np.searchsorted(benign, attack_scores, side="right")
        counts += np.bincount(type_ids, minlength=len(names))
        twice_wins += np.bincount(type_ids, weights=left + right, minlength=len(names))

    per_type = []
    for i in sorted(np.flatnonzero(counts), key=lambda index: names[index]):
        per_type.append({"attack_type": names[i], "n_attack": int(counts[i]),
                         "previously_inverted_5pct": names[i] in PREVIOUSLY_INVERTED,
                         "auroc": float(twice_wins[i] / (2 * len(benign) * counts[i]))})
    overall["mean_per_attack_auroc"] = float(np.mean([row["auroc"] for row in per_type]))
    groups = []
    flagged = np.array([name in PREVIOUSLY_INVERTED for name in names])
    for label, selected in [("previously_inverted", flagged), ("other_attacks", ~flagged)]:
        selected = selected & (counts > 0)
        n = int(counts[selected].sum())
        if n:
            groups.append({"group": label, "n_types": int(selected.sum()), "n_attack": n,
                           "auroc": float(twice_wins[selected].sum() / (2 * len(benign) * n))})
    return overall, per_type, groups


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
