# This code is part of a Qiskit project.
#
# (C) Copyright UKRI-STFC (Hartree Centre) 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Numerical checks for empirical V-information and training-set selection."""

from unittest import TestCase

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

from qiskit_machine_learning.neural_networks import SamplerQNN
from qiskit_machine_learning.utils.v_information import (
    null_circuit,
    pointwise_information,
    select_subset,
)


class TestVInformation(TestCase):
    """Use small distributions with known log ratios."""

    def test_log_of_mean(self):
        """Zero ensemble members are valid when the mean is positive."""
        data = [[[1, 0], [1, 0]], [[0.5, 0.5], [0, 1]]]
        null = [[0, 1], [0.5, 0.5]]
        scores = pointwise_information(data, null, ["z", "a"], classes=["z", "a"])
        # The ratios are (3/4)/(1/4) and (1/2)/(3/4).
        np.testing.assert_allclose(scores, [np.log2(3), np.log2(2 / 3)])
        self.assertAlmostEqual(scores.mean(), 0.5)

    def test_label_order_and_small_probabilities(self):
        """Keep negative scores and finite small probabilities without clipping."""
        scores = pointwise_information(
            [[1, 2.0**-900], [0.25, 0.75]], [0.5, 0.5], [-3, 7], classes=[7, -3]
        )
        np.testing.assert_array_equal(scores, [-899, -1])

    def test_invalid_distributions(self):
        """Validate members individually, including rows that average to a valid row."""
        row = [0.5, 0.5]
        for data, null in [
            ([], row),
            (row, row),
            ([[1.1, -0.1]], row),
            ([[1, 0]], [0, 1]),
            ([[0, 1]], row),
            ([[0.3, 0.6]], row),
            ([[np.nan, 0.5]], row),
            ([[[1.1, -0.1]], [[-0.1, 1.1]]], row),
            ([row], [np.inf, 0]),
            ([row], [0.5, 0.4]),
            ([row], [1]),
            ([row], [[row]]),
            ([[1j, 0]], row),
        ]:
            with self.subTest(data=data, null=null), self.assertRaises(ValueError):
                pointwise_information(data, null, [0], classes=[0, 1])

    def test_invalid_labels(self):
        """Reject ambiguous column orders and unmapped labels."""
        for labels, classes in [
            ([1], [0, 0]),
            ([0], [0]),
            ([2], [0, 1]),
            ([0, 1], [0, 1]),
            ([[0]], [0, 1]),
            ([0], [0, "1"]),
            ([True], [0, 1]),
            ([np.nan], [0, 1]),
        ]:
            with self.subTest(labels=labels, classes=classes), self.assertRaises(ValueError):
                pointwise_information([[0.5, 0.5]], [0.5, 0.5], labels, classes=classes)

    def test_selection(self):
        """Check draw weights, reproducibility, and sampling without replacement."""
        scores = [-2.0, 0.0, 1.0, 2.0]
        for seed in range(10):
            expected = np.random.default_rng(seed).choice(
                4, 2, replace=False, p=np.array([4, 2, 1, 0]) / 7
            )
            np.testing.assert_array_equal(select_subset(scores, 2, seed=seed), expected)
            np.testing.assert_array_equal(select_subset(scores, 2, seed=seed), expected)
        self.assertEqual(set(select_subset(scores, 3, seed=42)), {0, 1, 2})

    def test_invalid_draws(self):
        """Reject undefined weights, unsupported sizes, and invalid seeds."""
        for scores in ([], [1, 1], [1, np.inf], [np.nan, 0], [[1, 2]], [1j, 0]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                select_subset(scores, 1, seed=0)
        for size in (0, -1, 1.5, True, 2, 4):
            with self.subTest(size=size), self.assertRaises(ValueError):
                select_subset([1, 2, 2], size, seed=0)
        for seed in (-1, True, 0.1):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                select_subset([1, 2], 1, seed=seed)

    def test_null_states(self):
        """The prepared states differ and neither guarantees uniform readout."""
        plus = null_circuit(2, state="hadamard")
        zero = null_circuit(2, state="zero")
        np.testing.assert_allclose(Statevector(plus).probabilities(), [0.25] * 4)
        np.testing.assert_array_equal(Statevector(zero).probabilities(), [1, 0, 0, 0])
        plus.h([0, 1])
        self.assertAlmostEqual(Statevector(plus).probabilities()[0], 1)
        for width, state in [(0, "zero"), (True, "zero"), (2, "haar")]:
            with self.subTest(width=width, state=state), self.assertRaises(ValueError):
                null_circuit(width, state=state)

    def test_sampler_qnn(self):
        """Separate finite-shot probabilities from exact reference distributions."""
        angle = Parameter("x")
        circuit = QuantumCircuit(1)
        circuit.ry(angle, 0)
        qnn = SamplerQNN(
            circuit=circuit,
            input_params=[angle],
            sampler=StatevectorSampler(default_shots=4096, seed=123),
        )
        observed = qnn.forward([[np.pi / 3], [2 * np.pi / 3]], [])
        scores = pointwise_information(observed, [0.5, 0.5], [0, 1], classes=[0, 1])
        np.testing.assert_allclose(scores, np.log2(1.5), atol=0.08)
