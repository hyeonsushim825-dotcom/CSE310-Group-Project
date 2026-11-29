import unittest

import numpy as np
import torch

from angular_trimmed.trimmed import compute_centroid as trimmed_centroid
from oracle_centroid.oracle import compute_centroid as oracle_centroid
from unit_pmac.api import unit_direction_center


class CentroidTests(unittest.TestCase):

    def setUp(self):
        # Generate 95 benign embeddings and 5 attack embeddings.
        self.embeddings = np.zeros((100, 64), dtype=np.float32)
        self.embeddings[:95, 0] = 2.0
        self.embeddings[95:, 1] = 100.0

        # 0 = benign, 1 = attack.
        self.labels = np.zeros(100, dtype=np.int64)
        self.labels[95:] = 1

        self.benign_center = self.embeddings[:95].mean(axis=0)

    def test_output_format(self):
        trimmed = trimmed_centroid(self.embeddings)
        oracle = oracle_centroid(self.embeddings, self.labels)

        for centroid in [trimmed, oracle]:
            self.assertEqual(centroid.shape, (64,))
            self.assertEqual(centroid.dtype, np.float32)
            self.assertTrue(np.isfinite(centroid).all())
            self.assertGreater(np.linalg.norm(centroid), 0)

    def test_trimmed_centroid(self):
        centroid = trimmed_centroid(
            self.embeddings, trim_ratio=0.05
        )

        expected = self.benign_center / np.linalg.norm(
            self.benign_center
        )

        np.testing.assert_allclose(
            centroid, expected, atol=1e-6
        )

    def test_zero_trim_ratio(self):
        trimmed = trimmed_centroid(
            self.embeddings, trim_ratio=0.0
        )
        unit = unit_direction_center(self.embeddings)

        np.testing.assert_allclose(
            trimmed, unit, atol=1e-6
        )

    def test_oracle_centroid(self):
        centroid = oracle_centroid(
            self.embeddings, self.labels
        )

        np.testing.assert_allclose(
            centroid, self.benign_center, atol=1e-6
        )

    def test_tensor_input(self):
        embeddings = torch.from_numpy(self.embeddings)
        labels = torch.from_numpy(self.labels)

        np.testing.assert_allclose(
            trimmed_centroid(embeddings),
            trimmed_centroid(self.embeddings),
            atol=1e-6
        )

        np.testing.assert_allclose(
            oracle_centroid(embeddings, labels),
            oracle_centroid(self.embeddings, self.labels),
            atol=1e-6
        )

    def test_invalid_trim_ratio(self):
        with self.assertRaises(ValueError):
            trimmed_centroid(self.embeddings, trim_ratio=-0.1)

        with self.assertRaises(ValueError):
            trimmed_centroid(self.embeddings, trim_ratio=1.0)

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            oracle_centroid(self.embeddings, self.labels[:-1])

        with self.assertRaises(ValueError):
            oracle_centroid(self.embeddings, np.ones(100))


if __name__ == "__main__":
    unittest.main(verbosity=2)