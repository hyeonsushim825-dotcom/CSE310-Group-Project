"""Evaluate every team centroid on the unfiltered Fixed-200k 5% and 10% models.

Place beside train_ciciot.py. Run with the same CSE310 environment as the notebooks:
    python evaluate_unfiltered_centroids.py --check-only
    python evaluate_unfiltered_centroids.py
The default is both contamination levels on CUDA. For one condition, add --pct 5
or --pct 10. Completed outputs and a ZIP are written under runs/.
"""
import argparse
import csv
import json
import random
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import centroid_eval as common
from train_ciciot import load_trained_model


SEED = 42
BATCH = 1024
TRAIN_ROWS = 200_000
TEST_ROWS = 6_999_159
TEST_BENIGN = 164_869
REFERENCE_TOL = 5e-4  # Same Original Mean tolerance as centroid_eval.run.
ORIGINAL_AUROC = {5: 0.44683, 10: 0.29230}
PREVIOUS = {
    5: ("centroid_comparison_20261129_174500", "Centroid_Evaluation.ipynb"),
    10: ("centroid_comparison_10pct_20261130_105329", "Centroid_Evaluation_10pct.ipynb"),
}
METHODS = {
    "unit": "unit_pmac.api:unit_direction_center",
    "median": "geometric_median.median:compute_centroid",
    "trimmed": "angular_trimmed.trimmed:compute_centroid",
    "pmac": "unit_pmac.api:pmac_center",
    "oracle": "oracle_centroid.oracle:compute_centroid",
}
METRICS = ("overall_auroc", "reversed19_macro_auroc")


def notebook_summary(path):
    """Read the executed notebook's displayed summary when the old CSV is absent."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", []))
            required = ("checkpoint", "centroid_method", *METRICS)
            if not all(f"<th>{key}</th>" in html for key in required):
                continue
            end = html.index("</table>") + len("</table>")
            table = ET.fromstring(html[html.index("<table"):end])
            columns = [cell.text for cell in table.findall("./thead/tr/th")]
            return [dict(zip(columns, (cell.text for cell in row), strict=True))
                    for row in table.findall("./tbody/tr")]
    raise ValueError("Executed summary table missing")


def filtered_reference(root, pct):
    directory, notebook = PREVIOUS[pct]
    paths = (root / "runs" / directory / "summary.csv", root / notebook)
    expected = {(method, policy) for method in ("original_mean", *METHODS)
                for policy in ("distance", "random")}
    for path in paths:
        if not path.is_file():
            continue
        try:
            if path.suffix == ".csv":
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle))
            else:
                rows = notebook_summary(path)
            values = {}
            for row in rows:
                prefix, _, policy = row["checkpoint"].partition("_")
                key = row["centroid_method"], policy
                if prefix != f"c{pct:02d}" or key not in expected:
                    continue
                metrics = {name: float(row[name]) for name in METRICS}
                if key in values or not all(0 <= v <= 1 for v in metrics.values()):
                    raise ValueError(f"Invalid or duplicate filtered result: {key}")
                values[key] = metrics
            if set(values) != expected:
                raise ValueError("Incomplete filtered summary")
            return values, str(path.relative_to(root))
        except (ValueError, KeyError, ET.ParseError, csv.Error) as exc:
            print(f"Skipping reference {path.name}: {exc}", flush=True)
    print(f"Previous {pct}% filtered results unavailable. Their comparison cells will be blank.",
          flush=True)
    return {}, None


def load_test(root):
    x = common.load_x(root / common.TEST_X)
    y = np.load(root / common.TEST_Y, mmap_mode="r", allow_pickle=False)
    types = np.load(root / common.TEST_TYPES, mmap_mode="r", allow_pickle=False)
    if (len(x) != TEST_ROWS or y.shape != (len(x),) or types.shape != y.shape
            or not np.array_equal(np.unique(y), [0, 1])
            or np.count_nonzero(y == 0) != TEST_BENIGN):
        raise ValueError("Test files differ from the published Fixed-200k evaluation.")
    benign, attacks = common.type_groups(y, types)
    if len(attacks) != 33:
        raise ValueError(f"Expected 33 test attack types, found {len(attacks)}")
    return x, y, benign, attacks


def load_unfiltered(root, pct, device):
    folder = root / "datasets" / "new_contaminated_training_sets"
    train = folder / f"train_{pct}pct_contaminated.npy"
    labels = folder / f"train_{pct}pct_labels.npy"
    checkpoint_path = root / "runs" / f"fixed200k_c{pct:02d}_s42" / "final.pt"
    x = common.load_x(train)
    y = np.load(labels, allow_pickle=False)
    model, checkpoint = load_trained_model(checkpoint_path, device=device)
    meta = checkpoint["metadata"]
    config = meta["args"]
    digest = common.sha256(train)
    if (x.shape != (TRAIN_ROWS, 39) or list(x.shape) != meta["used_shape"]
            or digest != meta["data_sha256"] or meta.get("smoke_test")
            or checkpoint["epoch"] != 200 or config["epochs"] != 200
            or config["seed"] != SEED or config["batch_size"] != BATCH):
        raise ValueError(f"{pct}% checkpoint does not match the unfiltered Fixed-200k training file/settings.")
    if (y.shape != (len(x),) or not np.isin(y, [0, 1]).all()
            or np.count_nonzero(y == 1) != TRAIN_ROWS * pct // 100):
        raise ValueError(f"{pct}% full training label file has incorrect dimensions or attack count.")
    original = common.centroid_vector(checkpoint["centroid"])
    info = {"checkpoint": str(checkpoint_path.relative_to(root)), "train": str(train.relative_to(root)),
            "train_sha256": digest, "oracle_labels": str(labels.relative_to(root)),
            "labels_sha256": common.sha256(labels), "train_rows": len(x),
            "train_attack_rows": int(np.count_nonzero(y == 1)), "epochs": checkpoint["epoch"]}
    return model, original, x, y, info


def fit_centers(model, original, train_x, train_y, functions, device):
    z = common.train_projections(model, train_x, device, BATCH)
    if not np.allclose(z.mean(0, dtype=np.float64), original, rtol=5e-4, atol=5e-5):
        raise ValueError("Original Mean differs from the checkpoint. Check model and row order.")
    centers = {"original_mean": original}
    for method, func in functions.items():
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if device == "cuda":
            torch.cuda.manual_seed_all(SEED)
        context = dict(train_embeddings=z, train_x=train_x, model=model, device=device,
                       batch_size=BATCH, seed=SEED)
        if method == "oracle":
            context["train_labels"] = train_y  # Full original row order: no kept-index lookup.
        kwargs = {"trim_ratio": 0.05} if method == "trimmed" else {}
        centers[method] = common.call_method(method, func, context, kwargs)
    return centers


def comparison(row, reference, source):
    method = row["centroid_method"]
    result = {key: row[key] for key in ("contamination_pct", "centroid_method", "oracle_diagnostic")}
    for metric in METRICS:
        unfiltered = row[metric]
        result["unfiltered_" + metric] = unfiltered
        for policy in ("distance", "random"):
            filtered = reference.get((method, policy), {}).get(metric)
            result[f"{policy}_{metric}"] = filtered
            result[f"{policy}_minus_unfiltered_{metric}"] = (
                None if filtered is None else filtered - unfiltered
            )
    result["filtered_reference"] = source
    return result


def score_case(pct, centers, model, test, device):
    x, y, benign, attacks = test
    scores = common.test_scores(model, x, centers, device, BATCH)
    summary, per_type, recovery = [], [], []
    baseline_types = {}
    for method in centers:  # Original Mean is inserted first in fit_centers.
        metrics, types = common.evaluate_scores(y, scores.pop(method), benign, attacks)
        if method == "original_mean":
            baseline = metrics
            baseline_types = {row["attack_type"]: row["auroc"] for row in types}
            if abs(metrics["overall_auroc"] - ORIGINAL_AUROC[pct]) > REFERENCE_TOL:
                raise ValueError(f"{pct}% unfiltered Original Mean AUROC is {metrics['overall_auroc']:.6f}, "
                                 f"expected {ORIGINAL_AUROC[pct]:.5f}. Check checkpoint and test files.")
        keys = {"checkpoint": f"c{pct:02d}", "contamination_pct": pct,
                "filter": "unfiltered", "centroid_method": method, "oracle_diagnostic": method == "oracle"}
        summary.append({**keys, **metrics,
                        "delta_overall_vs_original": metrics["overall_auroc"] - baseline["overall_auroc"],
                        "delta_19_macro_vs_original": metrics["reversed19_macro_auroc"] - baseline["reversed19_macro_auroc"]})
        for row in types:
            item = {**keys, **row}
            per_type.append(item)
            if row["reversed19"]:
                original = baseline_types[row["attack_type"]]
                recovery.append({**item, "original_mean_auroc": original, "delta_vs_original": row["auroc"] - original})
        print(f"  {method:14s} overall {metrics['overall_auroc']:.5f}   19-type mean "
              f"{metrics['reversed19_macro_auroc']:.5f}", flush=True)
    return summary, per_type, recovery


def run(root, percentages, device, check_only=False):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Activate the same venv312 environment as the evaluation notebooks.")
    print(f"Device: {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}", flush=True)
    functions = common.load_methods([f"{k}={v}" for k, v in METHODS.items()], root)
    test = load_test(root)
    print(f"Test: {len(test[0]):,} rows, {len(test[3])} attack types", flush=True)
    tables = {"summary": [], "per_attack": [], "reversed19_recovery": [], "filtering_comparison": []}
    manifest = {"status": "in_progress", "requested_pct": list(percentages), "device": device,
                "seed": SEED, "batch_size": BATCH, "method_functions": METHODS, "trim_ratio": 0.05,
                "test_files": [common.TEST_X, common.TEST_Y, common.TEST_TYPES],
                "test_rows": len(test[0]), "test_benign_rows": len(test[2]),
                "historical_19_types": list(common.REVERSED_19), "completed": {}}
    if not check_only:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out = root / "runs" / f"centroid_unfiltered_{stamp}"
        (out / "centroids").mkdir(parents=True, exist_ok=False)
        manifest_path = out / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for pct in percentages:
        model, original, x, y, info = load_unfiltered(root, pct, device)
        reference, source = filtered_reference(root, pct)
        print(f"{pct}% unfiltered: {len(x):,} training rows, {info['train_attack_rows']:,} attack rows. "
              f"Filtered reference: {source or 'unavailable'}", flush=True)
        if check_only:
            continue
        centers = fit_centers(model, original, x, y, functions, device)
        summary, per_type, recovery = score_case(pct, centers, model, test, device)
        for method, center in centers.items():
            np.save(out / "centroids" / f"c{pct:02d}_unfiltered_{method}.npy", center, allow_pickle=False)
        tables["summary"].extend(summary)
        tables["per_attack"].extend(per_type)
        tables["reversed19_recovery"].extend(recovery)
        tables["filtering_comparison"].extend(comparison(row, reference, source) for row in summary)
        for name, rows in tables.items():
            common.write_csv(out / f"{name}.csv", rows)
        manifest["completed"][str(pct)] = {**info, "filtered_reference": source}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if check_only:
        print("Preflight passed. Training/test inputs and method imports are ready.", flush=True)
        return
    manifest["status"] = "complete"
    manifest["filtered_comparison_complete"] = all(
        case["filtered_reference"] is not None for case in manifest["completed"].values()
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    print(f"Results: {out}\nZIP: {archive}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pct", type=int, choices=(5, 10), nargs="+", default=[5, 10])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without fitting or scoring.")
    args = parser.parse_args()
    run(Path(__file__).resolve().parent, list(dict.fromkeys(args.pct)), args.device, args.check_only)
