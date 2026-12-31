# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2026.
# (C) Copyright UKRI-STFC (Hartree Centre) 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test batched sub-kernel loss function."""

import unittest
from unittest.mock import MagicMock, patch

from test import QiskitMachineLearningTestCase

import numpy as np
from scipy.optimize import OptimizeResult

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_machine_learning.kernels import TrainableFidelityStatevectorKernel
from qiskit_machine_learning.kernels.algorithms import QuantumKernelTrainer
from qiskit_machine_learning.utils.loss_functions.kernel_loss_functions import (
    BatchedSubKernelSVCLoss,
    SVCLoss,
)


class TestSubKernelLossFunctions(QiskitMachineLearningTestCase):
    """Test batched sub-kernel loss function."""

    def setUp(self):
        super().setUp()
        np.random.seed(123)
        self.data = np.array(
            [
                [0],
                [1],
                [2],
                [3],
                [4],
                [5],
                [6],
                [7],
                [8],
                [9],
            ]
        )

        self.labels = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])

    def test_binary_sampling_only(self):
        """A third class must not silently disappear from the sampled batches."""
        for labels in (np.zeros(6), np.repeat([0, 1, 2], 2)):
            with self.subTest(labels=labels):
                with self.assertRaisesRegex(ValueError, "exactly two classes"):
                    BatchedSubKernelSVCLoss(self.data[:6], labels, sub_kernel_size=3)

    def test_reject_multiclass_fold(self):
        """Reject a changed fold before replacing the previous sampling pools."""
        loss = BatchedSubKernelSVCLoss(self.data, self.labels, sub_kernel_size=3)
        labels = np.repeat([0, 1, 2], 2)
        kernel = MagicMock()
        kernel.evaluate.return_value = np.eye(3)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "exactly two classes"):
                loss.evaluate([], kernel, self.data[:6], labels)
        np.testing.assert_array_equal(loss.labels, self.labels)

    def test_sample_counts_preserve_ratio(self):
        """Test sample counts preserve the class ratio."""
        loss = BatchedSubKernelSVCLoss(self.data, self.labels, sub_kernel_size=5)
        np.testing.assert_array_equal(loss.sample_counts, [3, 2])

    def test_sample_counts_round(self):
        """Test sample counts are rounded correctly."""
        loss = BatchedSubKernelSVCLoss(self.data, self.labels, sub_kernel_size=6)
        np.testing.assert_array_equal(loss.sample_counts, [4, 2])

    def test_sample_counts_clip(self):
        """Test sample counts are clipped to include both classes."""
        labels = np.array([0] * 9 + [1])

        loss = BatchedSubKernelSVCLoss(self.data, labels, sub_kernel_size=2)

        np.testing.assert_array_equal(loss.sample_counts, [1, 1])

    def test_batch_subkernels(self):
        """Test batch construction of sub-kernels."""
        loss = BatchedSubKernelSVCLoss(
            self.data,
            self.labels,
            sub_kernel_size=5,
            batch_size=2,
        )

        subkernels = loss._batch_subkernels()

        self.assertEqual(len(subkernels), 2)

        for data, labels in subkernels:
            self.assertEqual(len(data), 5)
            self.assertEqual(np.sum(labels == 0), 3)
            self.assertEqual(np.sum(labels == 1), 2)
            self.assertEqual(len(np.unique(data)), 5)

    def test_unique_sampling_without_replacement(self):
        """Test samples are unique."""
        loss = BatchedSubKernelSVCLoss(
            self.data,
            self.labels,
            sub_kernel_size=5,
            batch_size=2,
        )

        subkernels = loss._batch_subkernels()

        sampled = np.concatenate([subkernel_data for subkernel_data, _ in subkernels])

        self.assertEqual(len(np.unique(sampled, axis=0)), 10)

    def test_class_groups_reset_independently(self):
        """Test class groups reset independently."""
        loss = BatchedSubKernelSVCLoss(
            self.data,
            self.labels,
            sub_kernel_size=4,
            batch_size=2,
        )

        loss._batch_subkernels()

        self.assertEqual(len(loss.unused_idxs[0]), 2)
        self.assertEqual(len(loss.unused_idxs[1]), 0)

        loss.batch_size = 1
        loss._batch_subkernels()

        self.assertEqual(len(loss.unused_idxs[0]), 0)
        self.assertEqual(len(loss.unused_idxs[1]), 2)

    def test_reuse_trainer_across_folds(self):
        """A full-size batch must match SVCLoss when data or labels change."""

        def evaluate_once(fun, x0):
            return OptimizeResult(x=x0, fun=fun(x0), nfev=1)

        theta = Parameter("theta")
        circuit = QuantumCircuit(1)
        circuit.ry(Parameter("x"), 0)
        circuit.rz(theta, 0)
        kernel = TrainableFidelityStatevectorKernel(
            feature_map=circuit, training_parameters=[theta]
        )
        data = np.array([0, 0, np.pi, np.pi])[:, None]
        labels = np.array([0, 0, 1, 1])
        loss = BatchedSubKernelSVCLoss(data, labels, sub_kernel_size=4)
        trainer = QuantumKernelTrainer(
            kernel, loss=loss, optimizer=evaluate_once, initial_point=[0]
        )

        self.assertAlmostEqual(trainer.fit(data, labels).optimal_value, 1.0)
        data = data[[0, 2, 1, 3]]
        self.assertAlmostEqual(trainer.fit(data, labels).optimal_value, 4.0)
        labels = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(trainer.fit(data, labels).optimal_value, 1.0)

    def test_sampling_pools_across_evaluations(self):
        """Keep the remaining samples until the training data or labels change."""
        loss = BatchedSubKernelSVCLoss(self.data, self.labels, sub_kernel_size=5)
        with patch.object(SVCLoss, "evaluate", return_value=1.0):
            kernel = MagicMock()
            loss.evaluate([0], kernel, self.data, self.labels)
            self.data += 1
            loss.evaluate([0], kernel, self.data, self.labels)
            self.assertEqual(len(loss.unused_idxs[0]), 3)

            loss.evaluate([1], kernel, self.data.copy(), self.labels.copy())
            self.assertEqual(loss.unused_idxs, {0: [], 1: []})

            self.labels[:2] = 1
            loss.evaluate([0], kernel, self.data, self.labels)
            np.testing.assert_array_equal(loss.sample_counts, [2, 3])

    def test_full_kernel_loss(self):
        """Without sub-sampling, use the current fold and record the standard SVC loss."""
        loss = BatchedSubKernelSVCLoss(self.data, self.labels)
        data, labels = self.data[4:8], self.labels[4:8]
        kernel = MagicMock()
        kernel.evaluate.return_value = np.eye(len(data))
        expected = SVCLoss().evaluate([0.2], kernel, data, labels)
        result = loss.evaluate([0.2], kernel, data, labels)

        np.testing.assert_array_equal(kernel.evaluate.call_args.args[0], data)
        self.assertAlmostEqual(result, expected)
        self.assertEqual(loss.loss_arr, [result])

    def test_encoder_parameters(self):
        """Split encoder and kernel weights and evaluate the encoded samples."""
        for size in (None, 4):
            with self.subTest(sub_kernel_size=size):
                encoder = MagicMock(num_weights=1)
                encoder.encode.side_effect = lambda data: data + 1
                kernel = MagicMock()
                kernel.evaluate.return_value = np.eye(size or len(self.data))
                loss = BatchedSubKernelSVCLoss(
                    self.data, self.labels, sub_kernel_size=size, encoder=encoder
                )
                loss.evaluate([0.2, 0.3], kernel, self.data, self.labels)

                encoder.set_weights.assert_called_once_with([0.2])
                kernel.assign_training_parameters.assert_called_once_with([0.3])
                samples = encoder.encode.call_args.args[0]
                np.testing.assert_array_equal(kernel.evaluate.call_args.args[0], samples + 1)

    def test_batched_evaluate_returns_average_loss(self):
        """Test batched evaluation returns the average loss."""
        loss = BatchedSubKernelSVCLoss(
            self.data,
            self.labels,
            sub_kernel_size=4,
            batch_size=2,
        )

        batch_1 = (self.data[:4], np.array([0, 0, 1, 1]))
        batch_2 = (self.data[4:8], np.array([0, 0, 1, 1]))

        loss._batch_subkernels = MagicMock(return_value=[batch_1, batch_2])

        with patch.object(SVCLoss, "evaluate", side_effect=[1.0, 3.0]) as mock_evaluate:
            result = loss.evaluate(
                np.array([0.1, 0.2]),
                MagicMock(),
                self.data,
                self.labels,
            )

        self.assertEqual(result, 2.0)
        self.assertEqual(loss.loss_arr, [2.0])
        self.assertEqual(mock_evaluate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
