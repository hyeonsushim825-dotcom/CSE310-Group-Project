# Angular Trimmed Centroid and Oracle Clean Centroid

## 1. Overview

This implementation includes two centroid methods for the CLAN
contamination experiment:

- Angular Trimmed Centroid
- Oracle Clean Centroid

Both methods use existing trained checkpoints and training
embeddings without retraining the model.

The goal is to reduce or understand the effect of contaminated
training samples on centroid estimation and anomaly detection
performance.

## 2. Methods

### Angular Trimmed Centroid

Angular Trimmed Centroid extends the Unit Direction Center
by excluding embeddings that are far from the initial centroid.

The method follows these steps:

1. Normalize each training embedding using L2 normalization.
2. Calculate the initial centroid from the normalized embeddings.
3. Calculate the cosine distance between each embedding and
   the initial centroid.
4. Exclude the embeddings with the largest distances.
5. Calculate the final centroid using the remaining embeddings.
6. Normalize the final centroid.

The default trimming ratio is 0.05 (5%).

This method does not use training labels. Samples are excluded
only from centroid calculation, not from the original training
dataset. No model retraining is required.

When the trimming ratio is 0, the method is equivalent to
the Unit Direction Center within numerical tolerance.

### Oracle Clean Centroid

Oracle Clean Centroid calculates the mean of benign training
embeddings using ground-truth training labels.

The method follows these steps:

1. Identify benign training samples using label 0.
2. Select the corresponding training embeddings.
3. Calculate the mean of the benign embeddings.

Unlike Angular Trimmed Centroid, this method uses raw
embeddings without L2 normalization to follow the Original
Mean centroid calculation.

Oracle Clean Centroid is used for diagnostic purposes.
It helps investigate whether contaminated samples in centroid
calculation contribute to the decrease in detection performance.

Since this method requires training labels, it should not be
considered an unsupervised detection method.

## 3. File Structure

```text
CSE310-Group-Project/
├── angular_trimmed/
│   ├── __init__.py
│   └── trimmed.py
├── oracle_centroid/
│   ├── __init__.py
│   └── oracle.py
├── test_trimmed_oracle.py
├── TRIMMED_ORACLE_README.md
└── Centroid_Evaluation.ipynb
```

## 4. Function Usage

Both methods use the function call approach supported by
the common evaluation code.

### Angular Trimmed Centroid

```python
from angular_trimmed.trimmed import compute_centroid

centroid = compute_centroid(
    train_embeddings,
    trim_ratio=0.05
)
```

Parameters:

- `train_embeddings`: Raw training embeddings with shape (N, 64).
- `trim_ratio`: Fraction of embeddings excluded from centroid
  calculation. Default: 0.05.

### Oracle Clean Centroid

```python
from oracle_centroid.oracle import compute_centroid

centroid = compute_centroid(
    train_embeddings,
    train_labels
)
```

Parameters:

- `train_embeddings`: Raw training embeddings with shape (N, 64).
- `train_labels`: Binary training labels with shape (N,).
  - 0: Benign
  - 1: Attack

Both methods support NumPy arrays and PyTorch tensors as inputs.

The returned centroid is a NumPy array with:

- Shape: (64,)
- Data type: float32

## 5. Common Evaluation Setup

Both methods are registered in the 1. Settings section of
`Centroid_Evaluation.ipynb`.

```python
METHODS = {
    "unit": "unit_pmac.api:unit_direction_center",
    "pmac": "unit_pmac.api:pmac_center",
    "median": "geometric_median.median:compute_centroid",
    "trimmed": "angular_trimmed.trimmed:compute_centroid",
    "oracle": "oracle_centroid.oracle:compute_centroid",
}

METHOD_KWARGS = {
    "trimmed": {"trim_ratio": 0.05},
}
```

The common evaluation code automatically provides the training
embeddings and the aligned training labels for Oracle.

No additional centroid files or model retraining are required.

## 6. Evaluation Conditions

The following conditions are kept the same for all methods:

- Fixed-200k 5% Distance checkpoint
- Fixed-200k 5% Random checkpoint
- Corresponding filtered training datasets (190,000 samples each)
- Same held-out test dataset
- Same anomaly score: 1 - cosine_similarity
- Same evaluation metrics

The results are compared against the Original Mean centroid
for each checkpoint.

The evaluation includes:

- Overall AUROC
- Per-attack AUROC
- AUROC recovery for the 19 previously reversed attack types

## 7. Testing

Run the following command from the project root:

```bash
python -m unittest -v test_trimmed_oracle
```

The tests use synthetic embeddings with 95 benign samples
and 5 attack samples.

The tests check:

- Centroid shape and data type
- Angular Trimmed Centroid calculation
- Consistency with Unit Direction Center at a 0% trimming ratio
- Oracle Clean Centroid calculation
- NumPy and PyTorch input compatibility
- Invalid trimming ratios
- Invalid training labels

All seven unit tests passed in the local CPU environment.

Actual detection performance on CICIoT2023 will be evaluated
using the common evaluation notebook on the GPU server.

## 8. GPU Server Execution

1. Pull the latest main branch.

   ```bash
   git pull origin main
   ```

2. Open `Centroid_Evaluation.ipynb`.

3. Select the `Python 3.12 (CSE310)` kernel.

4. Run the notebook sections in order:

   - 1. Settings
   - 2. Preflight
   - 3. Evaluate
   - 4. Analysis — Overall AUROC
   - 5. Analysis — 19 Reversed Attack Types

5. Save the executed notebook and generated results.

For more details, refer to `CENTROID_EVAL_RUN_GUIDE_KO.md`.

## 9. Limitations

- Angular Trimmed Centroid may exclude legitimate benign
  samples that are far from the initial centroid.
- The initial centroid may still be affected by contamination.
- The 5% trimming ratio is fixed before evaluation and may
  not be optimal for every dataset.
- Oracle Clean Centroid requires ground-truth training labels
  and is used only for diagnostic analysis.
- Neither method changes the learned embedding space.
- Passing synthetic tests does not guarantee improved AUROC
  on the actual dataset.