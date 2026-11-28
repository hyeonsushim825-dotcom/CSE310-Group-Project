"""Compare frozen CLAN scoring centers. Run from the team repository root with python -m."""
import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from train_ciciot import load_features, load_trained_model, sha256
from .api import encode_rows, projection_batches
from .centers import fit_pmac, unit_direction_center


MODELS = {
    "clean": "clean_s42", "c05": "fixed200k_c05_s42", "c10": "fixed200k_c10_s42",
    "c05_distance": "fixed200k_c05_distance_s42", "c05_random": "fixed200k_c05_random_s42",
    "c10_distance": "fixed200k_c10_distance_s42", "c10_random": "fixed200k_c10_random_s42",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["c05_distance", "c05_random"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=1024, help="Encoder inference batch size")
    parser.add_argument("--eval-dir", type=Path, default=Path("datasets/evaluation"))
    parser.add_argument("--out", type=Path, help="New result directory; defaults to a timestamp in runs/")
    parser.add_argument("--fit-only", action="store_true", help="Save centers for the shared evaluator")
    parser.add_argument("--unit-only", action="store_true", help="Run Original Mean and Unit Direction only")
    parser.add_argument("--train-npy", type=Path, help="Matching scaled training NPY, for one model")
    parser.add_argument("--checkpoint", type=Path, help="Override the final.pt path, for one model")
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.models)) != len(args.models):
        parser.error("Use a positive batch size and specify each model once.")
    if (args.train_npy or args.checkpoint) and len(args.models) != 1:
        parser.error("--train-npy and --checkpoint require a single --models value.")
    return args


def resolve_train(name, metadata, override):
    """Resolve the exact NPY recorded by the trainer. Distance/random can have identical shapes."""
    expected = metadata.get("data_sha256")
    if not expected:
        raise ValueError("Checkpoint does not contain the training data_sha256.")
    if override:
        candidates = [override]
    else:
        recorded = metadata["args"].get("train_npy")
        candidates = [Path(recorded).expanduser()] if recorded else []
        if name == "clean":
            candidates += [Path("datasets/benign_train_200k_scaled.npy"),
                           Path("benign/benign_train_200k_scaled.npy")]
        else:
            pct = int(name[1:3])
            if "_" in name:
                kind = name.split("_")[1]
                candidates.append(Path("runs") / f"filter_fixed200k_{name}_s42" /
                                  f"train_{pct}pct_{kind}_s42.npy")
            else:
                candidates.append(Path("datasets/new_contaminated_training_sets") /
                                  f"train_{pct}pct_contaminated.npy")
    for path in dict.fromkeys(candidates):
        if path.is_file() and sha256(path) == expected:
            return path
    tried = ", ".join(map(str, candidates))
    raise ValueError(f"{name}: cannot find a training NPY matching SHA-256 {expected}. "
                     f"Tried: {tried}. Use --models {name} --train-npy PATH.")


@dataclass
class TestData:
    x: np.ndarray
    y: np.ndarray
    codes: np.ndarray
    type_names: list
    paths: dict
    hashes: dict


def prepare_test(directory):
    from .evaluation import load_labels

    paths = {key: directory / name for key, name in
             [("x", "test_X_scaled.npy"), ("y", "test_y_binary.npy"), ("types", "test_attack_types.npy")]}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Set --eval-dir, or use --fit-only to export centers.")
    x = np.load(paths["x"], mmap_mode="r", allow_pickle=False)
    if x.ndim != 2 or not len(x) or x.dtype.kind not in "fiu":
        raise ValueError("Expected a nonempty matrix of scaled numeric test rows.")
    y, codes, names = load_labels(paths["y"], paths["types"], len(x))
    return TestData(x, y, codes, names, {k: str(v) for k, v in paths.items()},
                    {k: sha256(v) for k, v in paths.items()})


def evaluate(model, model_name, data, centers, device, batch_size, folder):
    from .evaluation import summarize_scores, write_rows

    score_dir = folder / "scores"
    score_dir.mkdir()
    arrays = {name: np.lib.format.open_memmap(score_dir / f"{name}_test.npy", mode="w+",
                                              dtype=np.float32, shape=(len(data.x),))
              for name in centers}
    tensors = {name: torch.as_tensor(value, dtype=torch.float32, device=device)[None]
               for name, value in centers.items()}
    # One forward pass through test rows per checkpoint; same cosine call as anomaly_scores().
    for start, z in projection_batches(model, data.x, device, batch_size):
        distances = torch.stack([1 - cosine_similarity(z, c, dim=1) for c in tensors.values()])
        if not torch.isfinite(distances).all():
            raise FloatingPointError("Non-finite anomaly scores.")
        for output, values in zip(arrays.values(), distances.cpu().numpy()):
            output[start:start + len(z)] = values
    summary, by_type, by_group = [], [], []
    for name, scores in arrays.items():
        scores.flush()
        overall, types, groups = summarize_scores(data.y, data.codes, data.type_names, scores)
        prefix = {"model": model_name, "center": name}
        summary.append(dict(prefix, **overall))
        by_type.extend(dict(prefix, **row) for row in types)
        by_group.extend(dict(prefix, **row) for row in groups)
        print(f"  {name:16s} AUROC {overall['overall_auroc']:.6f}", flush=True)
    # The three tables are for this checkpoint only. Compare like-for-like populations.
    for rows, key, metric in [(summary, "model", "overall_auroc"), (by_type, "attack_type", "auroc"),
                               (by_group, "group", "auroc")]:
        baseline = {r[key]: r[metric] for r in rows if r["center"] == "original_mean"}
        for row in rows:
            row["delta_auroc_vs_original"] = row[metric] - baseline[row[key]]
    write_rows(folder / "evaluation_summary.csv", summary)
    write_rows(folder / "per_attack_auroc.csv", by_type)
    write_rows(folder / "group_auroc.csv", by_group)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def run_one(name, args, data, folder):
    started = time.perf_counter()
    path = args.checkpoint or Path("runs") / MODELS[name] / "final.pt"
    model, checkpoint = load_trained_model(path, device=args.device)
    model.eval()
    metadata = checkpoint["metadata"]
    options = metadata["args"]
    if ("centroid" not in checkpoint or metadata.get("smoke_test") or
            checkpoint.get("epoch") != options["epochs"]):
        raise ValueError(f"{path}: use a completed full-data final.pt.")
    config = checkpoint["model_config"]
    raw = torch.as_tensor(checkpoint["centroid"]).detach().cpu().numpy().astype(np.float32)
    if raw.shape != (config["d_out"],) or not np.isfinite(raw).all() or np.linalg.norm(raw) <= 1e-8:
        raise ValueError(f"{path}: invalid saved centroid.")
    train_path = resolve_train(name, metadata, args.train_npy)
    x = load_features(train_path, expected_features=config["d_in"])
    if list(x.shape) != metadata["used_shape"]:
        raise ValueError("Training array shape does not match the checkpoint's used_shape.")
    if data and (data.x.shape[1] != x.shape[1] or data.hashes["x"] == metadata["data_sha256"]):
        raise ValueError("Check test feature width and separation from the training NPY.")

    def encode(values):
        return encode_rows(model, values, args.device, args.batch_size, len(raw))

    print(f"{name}: fitting from {train_path} ({len(x):,} rows)", flush=True)
    projections = encode(x)
    raw_check = projections.mean(axis=0, dtype=np.float64)
    centers = {"original_mean": raw, "unit_direction": unit_direction_center(projections)}
    decision = {"status": "not_requested"}
    if not args.unit_only:
        extra, decision = fit_pmac(x, projections, encode)
        centers.update(extra)
        print(f"  PMAC: {decision['status']}", flush=True)
    centers = {key: np.asarray(value, dtype=np.float32) for key, value in centers.items()}
    np.savez(folder / "centers.npz", **centers)
    record = {"model": name, "checkpoint": str(path), "checkpoint_sha256": sha256(path),
              "train_npy": str(train_path), "train_sha256": metadata["data_sha256"],
              "train_shape": list(x.shape), "training_seed": options.get("seed"),
              "training_epochs": options["epochs"], "training_batch_size": options.get("batch_size"),
              "model_config": config, "centers": list(centers), "pmac": decision,
              "raw_check_max_abs": float(np.max(np.abs(raw_check - raw))),
              "raw_check_allclose": bool(np.allclose(raw_check, raw, rtol=1e-5, atol=1e-6)),
              "fit_seconds": time.perf_counter() - started}
    del projections, x, checkpoint
    if not record["raw_check_allclose"]:
        print("  Check raw_check_max_abs in fit.json before interpreting results.", flush=True)
    if data:
        print(f"  Scoring {len(data.x):,} test rows for {len(centers)} centers ...", flush=True)
        evaluate(model, name, data, centers, args.device, args.batch_size, folder)
    record["total_seconds"] = time.perf_counter() - started
    save_json(folder / "fit.json", record)


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Activate the server environment or specify --device cpu.")
    out = args.out or Path("runs") / datetime.now().strftime("centroid_comparison_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out.resolve()}", flush=True)
    data = None if args.fit_only else prepare_test(args.eval_dir)
    info = {"models": args.models, "device": args.device, "batch_size": args.batch_size,
            "torch": str(torch.__version__), "numpy": np.__version__,
            "fit_only": args.fit_only, "unit_only": args.unit_only}
    if data:
        import sklearn
        info.update(test_paths=data.paths, test_sha256=data.hashes, test_rows=len(data.y),
                    sklearn=sklearn.__version__)
    save_json(out / "settings.json", info)
    for name in args.models:
        pending = out / f"{name}.partial"
        pending.mkdir()
        run_one(name, args, data, pending)
        pending.rename(out / name)
    print(f"Finished: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
