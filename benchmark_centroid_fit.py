"""Measure centroid fitting on a trained CLAN checkpoint in the school project.

Run in the project root with the CSE310 Python environment:
    python benchmark_centroid_fit.py --model c05_distance --repeats 3

One original projection pass is shared. Each timed fit starts in a fresh process
with the model, raw training rows, and embeddings resident. PMAC's additional
encoder calls are timed. Disk I/O, process startup, and test scoring are excluded.
Each CSV row records one first fit after a common encoder warm-up. CPU memory is
the Linux process RSS peak increase. GPU memory is the increase in PyTorch tensor
allocations. An empty memory field means the counter was unavailable.
"""
import argparse
import csv
from datetime import datetime
import gc
import importlib
import multiprocessing as mp
from pathlib import Path
import random
from statistics import median
import sys
import tempfile
from time import perf_counter


BATCH_SIZE = 1024
SEED = 42
METHODS = (
    "unit=unit_pmac.api:unit_direction_center",
    "median=geometric_median.median:compute_centroid",
    "trimmed=angular_trimmed.trimmed:compute_centroid",
    "pmac=unit_pmac.api:pmac_center",
)


def project_inputs(root, name, device):
    import torch
    from train_ciciot import load_trained_model

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    module = "centroid_eval_10pct" if name.startswith("c10") else "centroid_eval"
    evaluator = importlib.import_module(module)
    spec = evaluator.RUNS[name]
    model, checkpoint = load_trained_model(root / spec["checkpoint"], device=device)
    train_file = root / spec["train"]
    return evaluator, model, checkpoint, train_file


def prepare_embeddings(root, name, device, cache):
    import numpy as np

    evaluator, model, checkpoint, train_file = project_inputs(root, name, device)
    x = evaluator.load_x(train_file)
    metadata = checkpoint["metadata"]
    if (list(x.shape) != metadata["used_shape"]
            or evaluator.sha256(train_file) != metadata["data_sha256"]
            or metadata.get("smoke_test")
            or checkpoint["epoch"] != metadata["args"]["epochs"]):
        raise ValueError(f"Checkpoint and filtered training data do not match for {name}.")
    z = evaluator.train_projections(model, x, device, BATCH_SIZE)
    original = evaluator.centroid_vector(checkpoint["centroid"])
    if not np.allclose(z.mean(axis=0, dtype=np.float64), original, atol=5e-5, rtol=5e-4):
        raise ValueError("The mean of the projected training rows differs from the checkpoint.")
    np.save(cache, z, allow_pickle=False)


def rss_kib(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise OSError(f"{field} unavailable")


def measure_fit(root, name, device, cache, method_spec, trial):
    import numpy as np
    import torch

    evaluator, model, checkpoint, train_file = project_inputs(root, name, device)
    # Eager reads keep the input storage cost outside every method's measurement.
    x = np.array(evaluator.load_x(train_file), copy=True)
    z = np.load(cache, allow_pickle=False)
    method, func = next(iter(evaluator.load_methods([method_spec], root).items()))
    context = dict(train_embeddings=z, train_x=x, model=model, checkpoint=checkpoint,
                   device=device, batch_size=BATCH_SIZE, seed=SEED)
    kwargs = {"trim_ratio": 0.05} if method == "trimmed" else {}
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    evaluator.train_projections(model, x[:BATCH_SIZE], device, BATCH_SIZE)
    gc.collect()
    gpu_start = None
    if device == "cuda":
        torch.cuda.synchronize()
        gpu_start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    try:
        # Linux value 5 resets just this worker's RSS high-water counter.
        Path("/proc/self/clear_refs").write_text("5\n")
        rss_start = rss_kib("VmRSS")
    except OSError:
        rss_start = None

    start = perf_counter()
    evaluator.call_method(method, func, context, kwargs)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - start

    cpu_mib = None if rss_start is None else max(0, rss_kib("VmHWM") - rss_start) / 1024
    gpu_mib = None if gpu_start is None else (torch.cuda.max_memory_allocated() - gpu_start) / 2**20
    return dict(checkpoint=name, method=method, trial=trial, train_rows=len(x),
                batch_size=BATCH_SIZE, seed=SEED, device=device,
                device_name=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                torch_version=str(torch.__version__), fit_seconds=seconds,
                cpu_rss_extra_mib=cpu_mib, gpu_tensor_extra_mib=gpu_mib)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="CLAN project root")
    parser.add_argument("--model", default="c05_distance",
                        choices=("c05_distance", "c05_random", "c10_distance", "c10_random"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.repeats < 1 or not (root / "train_ciciot.py").is_file():
        parser.error("Use a positive repeat count and the CLAN project root.")
    sys.path.insert(0, str(root))  # Copied to fresh worker processes by spawn.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = root / "runs" / f"centroid_fit_{args.model}_{stamp}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.csv")
    rows = []
    sequence = random.Random(SEED)
    with tempfile.TemporaryDirectory(prefix="clan-fit-") as tmp:
        cache = Path(tmp) / "train_projections.npy"
        pool_context = mp.get_context("spawn")
        with pool_context.Pool(1, maxtasksperchild=1) as pool, partial.open("x", newline="") as handle:
            print(f"Preparing {args.model} embeddings on {args.device} ...", flush=True)
            pool.apply(prepare_embeddings, (root, args.model, args.device, cache))
            writer = None
            for trial in range(1, args.repeats + 1):
                for spec in sequence.sample(METHODS, k=len(METHODS)):
                    row = pool.apply(measure_fit, (root, args.model, args.device, cache, spec, trial))
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                    rows.append(row)
                    print(f"Trial {trial}  {row['method']}: {row['fit_seconds']:.4f} s", flush=True)
    partial.rename(out)
    print("\nMedian of individual fits (extra memory in MiB)")
    print("method        seconds     CPU RSS    GPU tensor")
    for method in sorted({row["method"] for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        values = []
        for key in ("fit_seconds", "cpu_rss_extra_mib", "gpu_tensor_extra_mib"):
            samples = [row[key] for row in selected if row[key] is not None]
            values.append(f"{median(samples):.4f}" if len(samples) == len(selected) else "n/a")
        print(f"{method:<9} " + " ".join(f"{value:>11}" for value in values))
    print(f"CSV: {out}")


if __name__ == "__main__":
    main()
