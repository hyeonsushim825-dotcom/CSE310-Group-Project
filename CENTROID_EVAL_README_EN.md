# CLAN Common Centroid Evaluation — Quick Start

## Scope

This evaluation compares centroid construction methods **without retraining**. It uses the frozen Fixed-200k 5% Distance (`c05_distance`) and 5% Random (`c05_random`) checkpoints, the corresponding filtered 190k training datasets, and the same held-out test set/score as `CLAN_Evaluation_Analysis_200k.ipynb`: `1 - cosine_similarity`. Original Mean is the checkpoint baseline. The Oracle method may use **training labels only** and is diagnostic.

Both the Notebook and CLI call the **same `centroid_eval.py` engine**. Results include overall AUROC, AP, trapezoidal PR-AUC, 33 per-attack/macro AUROC, and historical 19-type recovery (delta versus Original Mean).

## File layout

Place `centroid_eval.py`, `Centroid_Evaluation.ipynb`, `CENTROID_EVAL_README_KO.md`, `CENTROID_EVAL_README_EN.md`, and `CENTROID_EVAL_RUN_GUIDE_KO.md` in the repository root beside `train_ciciot.py`. Do not commit large datasets, checkpoints or generated `runs/` outputs.

## Integration: choose per method

**Option A — Python function:** Enter the real `module:function` under `METHODS` in **1. Settings**. The engine provides raw unnormalized float32 `train_embeddings` `(N,64)`, and may pass `model`, `train_x`, `checkpoint`, `device`, `batch_size`, `seed`, plus `train_labels` for **Oracle only**. Return a finite, nonzero `(64,)` torch Tensor or NumPy array. Use `METHOD_KWARGS` for necessary function parameters.

```python
METHODS = {"unit": "centroids.unit:compute_centroid"}  # EXAMPLE ONLY
METHOD_KWARGS = {}
```

**Option B — Saved `.npy`:** The method author supplies a command that generates **two** model-specific `(64,)` `.npy` files, such as `centroid_outputs/c05_distance_pmac.npy` and `centroid_outputs/c05_random_pmac.npy`. Run that command **before** the Notebook. Enter the relative path pattern under `SAVED_CENTROIDS`:

```python
SAVED_CENTROIDS = {"pmac": "centroid_outputs/{model}_pmac.npy"}  # EXAMPLE
```

The pattern replaces `{model}` with `c05_distance`/`c05_random`. Each centroid must come from its matching checkpoint and 190k training data. You may mix the two options **across methods**, but never list one method in both dictionaries. The Notebook is intentionally **unconfigured** until the teammate implementations and real paths are known; do not treat commented examples as working imports.

## Notebook sections (exact headings)

Select the Jupyter kernel **`Python 3.12 (CSE310)`** on the GPU server, and open `Centroid_Evaluation.ipynb` from the repository root.

1. **1. Settings:** Fill real `METHODS` / `METHOD_KWARGS` / `SAVED_CENTROIDS`, select `RUN_EVALUATION=True`.
2. **2. Preflight:** Verify CUDA, training/checkpoint SHA256, test file shapes, function signatures or `.npy` vectors; stop if it fails.
3. **3. Evaluate:** Calculate both checkpoints using the shared engine and write CSV outputs.
4. **4. Analysis — Overall AUROC:** Metrics and overall bar chart.
5. **5. Analysis — 19 Reversed Attack Types:** Fixed 19-type recovery tables, heatmaps and 33-type details.

For a final comparison, keep `REQUIRE_ALL_METHODS=True` and the agreed `EXPECTED_METHODS` list. Any missing method intentionally stops Preflight. The engine will not silently report a baseline-only run as a complete comparison.

## Outputs and reviewing old results

A new `runs/centroid_comparison_YYYYMMDD_HHMMSS/` contains `summary.csv`, `per_attack.csv`, `reversed19_recovery.csv`, `manifest.json`, and `centroids/*.npy`. The Notebook also writes `figures/*.png`. Save the executed Notebook and the output directory together.

To inspect old results, use `RUN_EVALUATION=False` and set `RESULT_DIR` to **the exact folder**. No automatic latest-run selection.

The code's synthetic CPU check (`python centroid_eval.py --smoke-test`) does not verify teammates' actual formulas or full GPU integration. Do not disable historical Original Mean reference checks when reporting real results.
