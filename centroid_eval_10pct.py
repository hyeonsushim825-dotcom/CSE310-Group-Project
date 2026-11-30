#!/usr/bin/env python3
"""Compare CLAN centroids on the fixed-200k 10% Distance/Random checkpoints.

Reuse train_ciciot.py for model loading. No retraining or changes to source data.
Teammate functions produce (64,) centroids; this script scores a shared test set.
Run `python centroid_eval_10pct.py --help` for commands.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import inspect
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

# 1. Experiment files: copied from CLAN_Evaluation_Analysis_200k.ipynb.
RUNS = {
    "c10_distance": {
        "checkpoint": "runs/fixed200k_c10_distance_s42/final.pt",
        "train": "runs/filter_fixed200k_c10_distance_s42/train_10pct_distance_s42.npy",
        "kept": "runs/filter_fixed200k_c10_distance_s42/train_10pct_distance_s42_kept_indices.npy",
        "reference_auroc": 0.58791,
    },
    "c10_random": {
        "checkpoint": "runs/fixed200k_c10_random_s42/final.pt",
        "train": "runs/filter_fixed200k_c10_random_s42/train_10pct_random_s42.npy",
        "kept": "runs/filter_fixed200k_c10_random_s42/train_10pct_random_s42_kept_indices.npy",
        "reference_auroc": 0.42433,
    },
}
LABELS = "datasets/new_contaminated_training_sets/train_10pct_labels.npy"
TEST_X = "datasets/evaluation/test_X_scaled.npy"
TEST_Y = "datasets/evaluation/test_y_binary.npy"
TEST_TYPES = "datasets/evaluation/test_attack_types.npy"

# Fixed 19 attack types previously reversed in BOTH 5% models (analysis cohort only).
REVERSED_19 = (
    "DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood", "DDoS-ICMP_Flood",
    "DDoS-ICMP_Fragmentation", "DDoS-PSHACK_FLOOD", "DDoS-RSTFINFLOOD",
    "DDoS-SYN_Flood", "DDoS-SlowLoris", "DDoS-SynonymousIP_Flood",
    "DDoS-TCP_Flood", "DDoS-UDP_Flood", "DDoS-UDP_Fragmentation",
    "DoS-HTTP_Flood", "DoS-SYN_Flood", "DoS-TCP_Flood", "DoS-UDP_Flood",
    "Mirai-greeth_flood", "Mirai-greip_flood", "Mirai-udpplain",
)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_x(path):
    """Open large feature matrices without loading the entire array into RAM."""
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 39 or x.dtype.kind not in "fiu":
        raise ValueError(f"Expected (N, 39) numeric features: {path}, got {x.shape}")
    return x


def centroid_vector(value):
    """Accept either torch.Tensor or np.ndarray; require finite (64,) output."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    center = np.asarray(value, dtype=np.float32)
    if center.shape != (64,) or not np.isfinite(center).all() or np.linalg.norm(center) < 1e-8:
        raise ValueError(f"Invalid centroid: expected finite nonzero (64,), got {center.shape}")
    return center


# 2. Teammate methods: NAME=module:function, or NAME=precomputed_{model}.npy.
def load_methods(specs, root):
    methods = {}
    for spec in specs:
        try:
            name, target = spec.split("=", 1)
            module_name, func_name = target.rsplit(":", 1)
        except ValueError as exc:
            raise ValueError(f"Use NAME=module:function, got {spec!r}") from exc
        if not name.isidentifier() or name == "original_mean" or name in methods:
            raise ValueError(f"Invalid/duplicate method name: {name!r}")
        # Import from project root (e.g., centroids.unit:compute_centroid).
        module = importlib.import_module(module_name)
        method = getattr(module, func_name)
        if not callable(method):
            raise TypeError(f"Not callable: {target}")
        methods[name] = method
    return methods


def call_method(name, func, context, extra):
    """Pass only arguments named by a method; avoid forcing one signature."""
    signature = inspect.signature(func)
    aliases = {
        "train_embeddings": "train_embeddings", "embeddings": "train_embeddings", "z_train": "train_embeddings",
        "model": "model", "train_x": "train_x", "x_train": "train_x",
        "checkpoint": "checkpoint", "device": "device", "batch_size": "batch_size", "seed": "seed",
        "train_labels": "train_labels", "labels": "train_labels", "y_train": "train_labels",
    }
    kwargs = {param: context[source] for param, source in aliases.items()
              if param in signature.parameters and source in context}
    if not isinstance(extra, dict):
        raise ValueError(f"Configuration for {name} must be an object")
    if name.lower().find("oracle") < 0 and any(k in extra for k in ("train_labels", "labels", "y_train")):
        raise ValueError(f"Only oracle methods may access training labels: {name}")
    kwargs.update(extra)
    try:
        signature.bind(**kwargs)
    except TypeError as exc:
        raise TypeError(f"Cannot call {name}: {exc}. Add a small adapter for this signature.") from exc
    return centroid_vector(func(**kwargs))


def oracle_labels(root, spec, n_train):
    """Align original 200k training labels to the filtered 180k row order."""
    y = np.load(root / LABELS, allow_pickle=False)
    kept = np.load(root / spec["kept"], allow_pickle=False)
    if (y.ndim != 1 or not np.isin(y, (0, 1)).all() or kept.shape != (n_train,)
            or kept.dtype.kind not in "iu" or np.any(kept < 0)
            or np.any(kept >= len(y)) or len(np.unique(kept)) != n_train):
        raise ValueError("Oracle labels/kept indices are missing or misaligned")
    return np.asarray(y[kept], dtype=np.int64)


# 3. Project raw embeddings once per checkpoint; no per-method retraining.
@torch.no_grad()
def train_projections(model, x, device, batch_size):
    z_all = np.empty((len(x), 64), dtype=np.float32)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        batch = torch.as_tensor(np.asarray(x[start:stop], dtype=np.float32).copy(), device=device)
        z = model(batch).cpu().numpy()
        if z.shape != (stop - start, 64) or not np.isfinite(z).all():
            raise ValueError("Invalid training embeddings")
        z_all[start:stop] = z
    return z_all


@torch.no_grad()
def test_scores(model, x, centers, device, batch_size):
    """One model forward per test batch; same 1-cosine score for every centroid."""
    names = list(centers)
    c = torch.as_tensor(np.stack([centers[name] for name in names]), device=device)
    result = {name: np.empty(len(x), dtype=np.float32) for name in names}
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        batch = torch.as_tensor(np.asarray(x[start:stop], dtype=np.float32).copy(), device=device)
        z = model(batch)
        score = (1 - F.cosine_similarity(z[:, None, :], c[None, :, :], dim=-1)).cpu().numpy()
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite anomaly scores")
        for j, name in enumerate(names):
            result[name][start:stop] = score[:, j]
        if start == 0 or (start // batch_size) % 1000 == 0:
            print(f"    scoring {stop:,}/{len(x):,}", flush=True)
    return result


# 4. Metrics follow the reference notebook: each attack type vs ALL benign rows.
def type_groups(y, types):
    if types.shape != y.shape or types.dtype.kind not in "US":
        raise ValueError("Test attack types must be aligned 1-D strings")
    benign_parts, parts = [], {}
    # Chunking avoids making many 7-million-row temporary arrays.
    for start in range(0, len(y), 100_000):
        stop = min(start + 100_000, len(y))
        ys, ts = np.asarray(y[start:stop]), np.asarray(types[start:stop])
        benign_parts.append(np.flatnonzero(ys == 0) + start)
        for label in np.unique(ts[ys == 1]):
            parts.setdefault(str(label), []).append(np.flatnonzero((ys == 1) & (ts == label)) + start)
    benign = np.concatenate(benign_parts)
    attacks = {k: np.concatenate(v) for k, v in sorted(parts.items())}
    if not len(benign) or len(attacks) == 0 or len(benign) + sum(map(len, attacks.values())) != len(y):
        raise ValueError("Missing or invalid test class labels")
    missing = set(REVERSED_19) - set(attacks)
    if missing:
        raise ValueError(f"The historical 19-type list is missing: {sorted(missing)}")
    return benign, attacks


def evaluate_scores(y, scores, benign, attacks):
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid score array")
    precision, recall, _ = precision_recall_curve(y, scores)
    overall = {
        "overall_auroc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "pr_auc_trapezoid": float(auc(recall, precision)),
    }
    benign_scores = scores[benign]
    per_type = []
    for kind, ids in attacks.items():
        values = np.concatenate([benign_scores, scores[ids]])
        labels = np.concatenate([np.zeros(len(benign), dtype=np.uint8), np.ones(len(ids), dtype=np.uint8)])
        per_type.append({"attack_type": kind, "n_attack": len(ids),
                         "auroc": float(roc_auc_score(labels, values)),
                         "reversed19": kind in REVERSED_19})
    old19 = [row for row in per_type if row["reversed19"]]
    overall["mean_per_attack_auroc"] = float(np.mean([row["auroc"] for row in per_type]))
    overall["reversed19_macro_auroc"] = float(np.mean([row["auroc"] for row in old19]))
    # Same benign pool for all types: attack-count-weighted mean equals pooled AUROC.
    overall["reversed19_pooled_auroc"] = float(np.average(
        [row["auroc"] for row in old19], weights=[row["n_attack"] for row in old19]))
    return overall, per_type


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


# 5. One entry point for CLI and Notebook. Existing data/model files are read-only.
def run(root, methods=None, saved=None, kwargs=None, device="auto", batch_size=1024,
        models=("c10_distance", "c10_random"), out=None, check_reference=True):
    root = Path(root).expanduser().resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from train_ciciot import load_trained_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if batch_size < 1 or not models or any(m not in RUNS for m in models) or len(set(models)) != len(models):
        raise ValueError("Invalid batch size or model name")
    methods, saved, kwargs = methods or {}, saved or {}, kwargs or {}
    if set(methods) & set(saved) or "original_mean" in (set(methods) | set(saved)):
        raise ValueError("Duplicate or reserved centroid method")
    if set(kwargs) - set(methods):
        raise ValueError("Method kwargs provided for an unknown function")
    if len(models) > 1 and any("{model}" not in p for p in saved.values()):
        raise ValueError("Use {model} in each saved centroid filename when evaluating both models")

    required = [root / TEST_X, root / TEST_Y, root / TEST_TYPES]
    for name in models:
        required.extend([root / RUNS[name][k] for k in ("checkpoint", "train")])
        if any("oracle" in m.lower() for m in methods):
            required.extend([root / LABELS, root / RUNS[name]["kept"]])
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))
    if not (root / "train_ciciot.py").is_file():
        raise FileNotFoundError("Run from the CLAN project root")

    x_test = load_x(root / TEST_X)
    y_test = np.load(root / TEST_Y, mmap_mode="r", allow_pickle=False)
    test_types = np.load(root / TEST_TYPES, mmap_mode="r", allow_pickle=False)
    if y_test.shape != (len(x_test),) or not np.isin(np.unique(y_test), [0, 1]).all():
        raise ValueError("Test labels must be aligned binary 0/1")
    benign, attacks = type_groups(y_test, test_types)
    if len(attacks) != 33:
        print(f"WARNING: expected 33 attack types, got {len(attacks)}", file=sys.stderr)

    if out is None:
        out = root / "runs" / ("centroid_comparison_10pct_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out = Path(out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier run.
    (out / "centroids").mkdir()

    summary_rows, per_type_rows, recovery_rows = [], [], []
    manifest = {"models": list(models), "methods": ["original_mean", *methods, *saved],
                "method_functions": {k: f"{v.__module__}:{v.__name__}" for k, v in methods.items()},
                "method_kwargs": kwargs, "saved_centroid_paths": saved,
                "device": device, "batch_size": batch_size, "seed": 42, "test_n": len(x_test),
                "test_files": [TEST_X, TEST_Y, TEST_TYPES],
                "oracle_is_diagnostic": True, "no_validation_set": True,
                "historical_19_types": list(REVERSED_19), "historical_19_source": "previously reversed at 5pct (not claimed reversed at 10pct)", "source": "CLAN_Evaluation_Analysis_200k.ipynb"}

    for name in models:
        print(f"\n=== {name} ===", flush=True)
        spec = RUNS[name]
        checkpoint_file, train_file = root / spec["checkpoint"], root / spec["train"]
        model, checkpoint = load_trained_model(checkpoint_file, device=device)
        meta = checkpoint["metadata"]
        train_x = load_x(train_file)
        # File identity and original mean must match the FIXED checkpoint.
        if (list(train_x.shape) != meta.get("used_shape") or
                sha256(train_file) != meta.get("data_sha256") or meta.get("smoke_test") or
                checkpoint.get("epoch") != meta.get("args", {}).get("epochs")):
            raise ValueError(f"Checkpoint/training file mismatch: {name}")
        original = centroid_vector(checkpoint["centroid"])
        z_train = train_projections(model, train_x, device, batch_size)
        if not np.allclose(z_train.mean(0, dtype=np.float64), original, atol=5e-5, rtol=5e-4):
            raise ValueError(f"Stored Original Mean does not match training embeddings: {name}")

        centers = {"original_mean": original}
        for method_name, func in methods.items():
            # Only explicitly named Oracle methods receive ground-truth TRAIN labels.
            context = {"train_embeddings": z_train, "train_x": train_x, "model": model,
                       "checkpoint": checkpoint, "device": device, "batch_size": batch_size, "seed": 42}
            if "oracle" in method_name.lower():
                context["train_labels"] = oracle_labels(root, spec, len(train_x))
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            if device.startswith("cuda"):
                torch.cuda.manual_seed_all(42)
            centers[method_name] = call_method(method_name, func, context, kwargs.get(method_name, {}))
        for method_name, pattern in saved.items():
            file = Path(pattern.replace("{model}", name))
            if not file.is_absolute():
                file = root / file
            centers[method_name] = centroid_vector(np.load(file, allow_pickle=False))
        for method_name, center in centers.items():
            np.save(out / "centroids" / f"{name}_{method_name}.npy", center)

        scores = test_scores(model, x_test, centers, device, batch_size)
        baseline_metrics, baseline_types = None, None
        for method_name, values in scores.items():
            metrics, rows = evaluate_scores(y_test, values, benign, attacks)
            if method_name == "original_mean":
                baseline_metrics = metrics
                baseline_types = {r["attack_type"]: r["auroc"] for r in rows}
                if check_reference and abs(metrics["overall_auroc"] - spec["reference_auroc"]) > 5e-4:
                    raise ValueError(f"Original Mean AUROC changed for {name}: "
                                     f"{metrics['overall_auroc']:.5f} vs {spec['reference_auroc']:.5f}")
            summary_rows.append({"checkpoint": name, "centroid_method": method_name,
                                 "oracle_diagnostic": "oracle" in method_name.lower(),
                                 **metrics,
                                 "delta_overall_vs_original": metrics["overall_auroc"] - baseline_metrics["overall_auroc"],
                                 "delta_19_macro_vs_original": metrics["reversed19_macro_auroc"] - baseline_metrics["reversed19_macro_auroc"]})
            for row in rows:
                entry = {"checkpoint": name, "centroid_method": method_name, **row}
                per_type_rows.append(entry)
                if row["reversed19"]:
                    recovery_rows.append({**entry, "original_mean_auroc": baseline_types[row["attack_type"]],
                                          "delta_vs_original": row["auroc"] - baseline_types[row["attack_type"]]})
            print(f"  {method_name:16} overall={metrics['overall_auroc']:.5f} "
                  f"19-macro={metrics['reversed19_macro_auroc']:.5f}", flush=True)
        write_csv(out / "summary.csv", summary_rows)
        write_csv(out / "per_attack.csv", per_type_rows)
        write_csv(out / "reversed19_recovery.csv", recovery_rows)
        manifest[name] = {"checkpoint": str(checkpoint_file), "train": str(train_file),
                          "train_sha256": meta["data_sha256"]}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        del model, checkpoint, z_train, train_x, scores
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    print(f"\nSaved results: {out}", flush=True)
    return out


# 6. Small CPU check: no project files, models, or datasets required.
def smoke_test():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = torch.nn.Linear(39, 64).eval()
    train_x = rng.normal(size=(38, 39)).astype(np.float32)
    test_x = rng.normal(size=(58, 39)).astype(np.float32)
    z = train_projections(model, train_x, "cpu", 16)
    center = centroid_vector(z.mean(0))
    test_y = np.array([0] * 19 + [1] * 39, dtype=np.uint8)
    test_types = np.array(["Benign"] * 19 + list(REVERSED_19) * 2 + ["OtherAttack"], dtype="<U36")
    benign, attacks = type_groups(test_y, test_types)
    scores = test_scores(model, test_x, {"original_mean": center}, "cpu", 16)["original_mean"]
    expected = 1 - F.cosine_similarity(model(torch.from_numpy(test_x)),
                                       torch.from_numpy(center)[None], dim=1).detach().numpy()
    np.testing.assert_allclose(scores, expected, atol=1e-6)
    metrics, rows = evaluate_scores(test_y, scores, benign, attacks)
    assert len(rows) == 20 and 0 <= metrics["overall_auroc"] <= 1

    def mock_oracle(train_embeddings, train_labels):
        return torch.tensor(train_embeddings[train_labels == 0].mean(0))

    oracle = call_method("oracle", mock_oracle, {"train_embeddings": z,
                       "train_labels": np.array([0] * 30 + [1] * 8)}, {})
    assert oracle.shape == (64,)
    print("CPU SMOKE TEST PASSED (scores, metrics, Tensor/NumPy, Oracle)")


# 7. CLI: use these same options inside the Notebook's setup cell.
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--models", nargs="+", choices=list(RUNS), default=list(RUNS))
    p.add_argument("--method", action="append", default=[], metavar="NAME=MODULE:FUNCTION")
    p.add_argument("--centroid-file", action="append", default=[], metavar="NAME=PATH_WITH_{model}")
    p.add_argument("--kwargs", type=Path, help="Optional JSON mapping method names to function kwargs")
    p.add_argument("--out", type=Path, help="New result directory (must not exist)")
    p.add_argument("--skip-reference-check", action="store_true", help="Synthetic tests only")
    p.add_argument("--smoke-test", action="store_true", help="CPU-only synthetic check; no data needed")
    args = p.parse_args()
    if args.smoke_test:
        smoke_test()
        return
    root = args.root.expanduser().resolve()
    sys.path.insert(0, str(root))
    methods = load_methods(args.method, root)
    saved = dict(item.split("=", 1) for item in args.centroid_file)
    kwargs = json.loads(args.kwargs.read_text()) if args.kwargs else {}
    run(root, methods, saved, kwargs, args.device, args.batch_size,
        args.models, args.out, check_reference=not args.skip_reference_check)


if __name__ == "__main__":
    main()
