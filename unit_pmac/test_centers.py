"""CPU checks. Run from the repository root: python -m unittest -v unit_pmac.test_centers"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from train_ciciot import anomaly_scores, load_trained_model
from . import api
from .centers import calibration_decision, hash_folds, unit_direction_center
from .evaluation import summarize_scores
from .run import resolve_train


ROOT = Path(__file__).resolve().parents[1]


class CenterTests(unittest.TestCase):
    def test_shared_unit_numpy_and_tensor(self):
        rng = np.random.default_rng(57)
        embeddings = rng.normal(size=(43, 64)).astype(np.float32)
        ref = unit_direction_center(embeddings).astype(np.float32)
        for value in [embeddings, torch.from_numpy(embeddings).requires_grad_()]:
            actual = api.unit_direction_center(value)
            self.assertEqual(actual.shape, (64,))
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_array_equal(actual, ref)
        with self.assertRaisesRegex(ValueError, "64"):
            api.unit_direction_center(embeddings[:, :39])
        embeddings[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            api.unit_direction_center(embeddings)

    def test_shared_pmac_input_contract(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(70, 39)).astype(np.float32)
        z = rng.normal(size=(70, 64)).astype(np.float32)
        model = torch.nn.Linear(39, 64).eval()
        with self.assertRaisesRegex(ValueError, "same rows"):
            api.pmac_center(z, train_x=x[:-1], model=model)
        with self.assertRaisesRegex(ValueError, "39"):
            api.pmac_center(z, train_x=x[:, :38], model=model)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            api.pmac_center(z, train_x=x, model=model, batch_size=0)
        with self.assertRaisesRegex(ValueError, "eval"):
            api.pmac_center(z, train_x=x, model=model.train())
        with self.assertRaisesRegex(ValueError, "unavailable"):
            api.pmac_center(z, train_x=np.zeros_like(x), model=model.eval())
        with self.assertRaisesRegex(ValueError, "width 64"):
            api.pmac_center(z, train_x=x, model=torch.nn.Linear(39, 1).eval())

    def test_unit_uses_every_direction_equally(self):
        z = np.array([[100., 0.], [0., 2.], [0., 3.], [0., 0.]])
        expected = np.array([1., 2.]) / np.sqrt(5)
        np.testing.assert_allclose(unit_direction_center(z), expected)
        np.testing.assert_allclose(unit_direction_center(z * [[.03], [5.], [3.], [1.]]), expected)
        with self.assertRaises(ValueError):
            unit_direction_center(np.array([[1., 0.], [-1., 0.]]))

    def test_hash_duplicates_and_gate(self):
        fit, blocks = hash_folds(np.array([[0., 1.], [-0., 1.], [0., 1.]]))
        self.assertTrue(np.all(fit == fit[0]) and np.all(blocks == blocks[0]))
        base = np.array([1., 0.])
        candidate = np.array([.99, np.sqrt(1 - .99 ** 2)])
        original = np.tile(candidate, (160, 1))
        augmented = np.tile(-candidate, (160, 1))
        ids = np.arange(160) % 4
        self.assertTrue(calibration_decision(original, augmented, ids, base, candidate)["accepted"])
        self.assertFalse(calibration_decision(original, original, ids, base, candidate)["accepted"])
        self.assertFalse(calibration_decision(original[:80], augmented[:80], ids[:80],
                                              base, candidate)["accepted"])

    def test_per_type_auroc_with_ties(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        scores = np.array([.5, .5, .6, .9, .1, .5])
        codes = np.array([0, 1, 0, 2, 1, 0])
        _, types, _ = summarize_scores(y, codes, ["Benign", "A", "B"], scores)
        for i, row in enumerate(types, start=1):
            mask = (y == 0) | (codes == i)
            self.assertAlmostEqual(row["auroc"], roc_auc_score(y[mask], scores[mask]))

    def test_repository_checkpoint_to_scores(self):
        rng = np.random.default_rng(42)
        cpu_env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            train = rng.normal(size=(960, 39)).astype(np.float32)
            test = rng.normal(size=(97, 39)).astype(np.float32)
            train_path = work / "train.npy"
            np.save(train_path, train)
            np.save(work / "test_X_scaled.npy", test)
            labels = np.arange(len(test)) % 2
            np.save(work / "test_y_binary.npy", labels)
            attack_types = np.where(np.arange(len(test)) % 4 == 1, "DDoS-UDP_Flood", "Backdoor_Malware")
            np.save(work / "test_attack_types.npy", np.where(labels == 0, "Benign", attack_types))
            subprocess.run([sys.executable, "train_ciciot.py", "--train-npy", str(train_path),
                            "--run-dir", str(work / "model"), "--device", "cpu", "--neurons", "12",
                            "--d-out", "64", "--batch-size", "64", "--epochs", "1"],
                           cwd=ROOT, env=cpu_env, check=True, stdout=subprocess.DEVNULL)
            checkpoint = work / "model/final.pt"
            subprocess.run([sys.executable, "-m", "unit_pmac.run", "--models", "c05_distance",
                            "--checkpoint", str(checkpoint), "--eval-dir", str(work), "--out",
                            str(work / "out"), "--device", "cpu", "--batch-size", "37"],
                           cwd=ROOT, env=cpu_env, check=True, stdout=subprocess.DEVNULL)
            model, ckpt = load_trained_model(checkpoint, "cpu")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                resolve_train("c05_distance", ckpt["metadata"], work / "test_X_scaled.npy")
            result = work / "out/c05_distance"
            info = json.loads((result / "fit.json").read_text())
            with np.load(result / "centers.npz", allow_pickle=False) as centers:
                self.assertEqual(set(centers.files), {"original_mean", "unit_direction", "unit_fit", "pmac"})
                np.testing.assert_array_equal(ckpt["centroid"].numpy(), centers["original_mean"])
                x_tensor = torch.from_numpy(train)
                with torch.no_grad():
                    z = torch.cat([model(batch) for batch in x_tensor.split(37)]).numpy()
                np.testing.assert_allclose(centers["unit_direction"], unit_direction_center(z),
                                           atol=1e-6, rtol=1e-6)
                # Public API and exported centers must work with the very same shared scoring code.
                z_tensor = torch.from_numpy(z).requires_grad_()
                direct = {"unit_direction": api.unit_direction_center(z_tensor),
                          "pmac": api.pmac_center(z_tensor, train_x=x_tensor, model=model, batch_size=37)}
                for key, vector in direct.items():
                    self.assertEqual(vector.shape, (64,))
                    self.assertEqual(vector.dtype, np.float32)
                    np.testing.assert_array_equal(vector, centers[key])
                if not info["pmac"]["accepted"]:
                    np.testing.assert_array_equal(centers["pmac"], centers["unit_fit"])
                with (result / "evaluation_summary.csv").open() as f:
                    metrics = {r["center"]: float(r["overall_auroc"]) for r in csv.DictReader(f)}
                for key in centers.files:
                    expected = anomaly_scores(model, test, centers[key], "cpu", 37)
                    actual = np.load(result / "scores" / f"{key}_test.npy")
                    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
                    self.assertAlmostEqual(metrics[key], roc_auc_score(labels, actual))
            for filename, key in [("per_attack_auroc.csv", "attack_type"), ("group_auroc.csv", "group")]:
                with (result / filename).open() as f:
                    rows = list(csv.DictReader(f))
                reference = {r[key]: float(r["auroc"]) for r in rows if r["center"] == "original_mean"}
                self.assertEqual(len(reference), 2)
                for row in rows:
                    self.assertAlmostEqual(float(row["delta_auroc_vs_original"]),
                                           float(row["auroc"]) - reference[row[key]])


if __name__ == "__main__":
    unittest.main()
