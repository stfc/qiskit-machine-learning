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

"""Empirical V-information for classification.

Use independently fitted data and null models for diagnostics. For the selection
heuristic, evaluate untrained initializations on training samples only. In both
cases average class probabilities before taking logarithms. See Sahin et al.,
`Which data samples matter when training a quantum model?
<https://arxiv.org/abs/2611.13103v1>`_, sections II and III.

.. autosummary::
   :toctree: ../stubs/

   pointwise_information
   select_subset
   null_circuit
"""

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit


def _probabilities(values: ArrayLike, ndim: int) -> np.ndarray:
    """Validate each distribution before aggregating an optional ensemble."""
    array = np.asarray(values)
    if array.ndim not in (ndim, ndim + 1) or not array.size or array.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty real probability array with an optional model axis.")
    array = array.astype(float, copy=False)
    if (
        not np.isfinite(array).all()
        or (array < 0).any()
        or (array > 1).any()
        or not np.allclose(array.sum(axis=-1), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("Each probability row must be finite, lie in [0, 1], and sum to one.")
    return array.mean(axis=0) if array.ndim > ndim else array


def pointwise_information(
    probabilities: ArrayLike,
    null_probabilities: ArrayLike,
    labels: ArrayLike,
    *,
    classes: ArrayLike,
) -> np.ndarray:
    """Return true-label log probability gains over a fixed null input, in bits.

    The empirical V-usable information estimate is the arithmetic mean of these
    scores for fitted predictors. Finite estimates can be negative. Scores at
    initialization describe model bias before training. They have a separate
    use in :func:`select_subset`.

    Args:
        probabilities: Shape (samples, classes) or (models, samples, classes).
        null_probabilities: Shape (classes,) or (models, classes). Each null
            predictor uses a single input independent of the sample and label.
        labels: One integer or string label per sample.
        classes: Distinct labels in column order, shared by both arrays.
            Use either strings or integers throughout.

    Returns:
        One score per sample. The function averages each ensemble independently.
        Rows must sum to one within an absolute tolerance of 1e-7.

    Raises:
        ValueError: If shapes, probabilities, or labels are invalid, or a mean
            true-label probability is zero. For finite shots, increase shots or
            apply and report an explicit smoothing rule before calling this function.
    """
    data = _probabilities(probabilities, 2)
    null = _probabilities(null_probabilities, 1)
    order = np.asarray(classes, dtype=object)
    targets = np.asarray(labels, dtype=object)
    rows, columns = data.shape
    if columns < 2 or order.shape != (columns,) or null.shape != (columns,):
        raise ValueError("Both predictors need the same two or more class columns.")
    if targets.shape != (rows,):
        raise ValueError("Provide one label per sample.")
    kind = str if isinstance(order[0], str) else Integral
    if any(
        isinstance(label, bool) or not isinstance(label, kind)
        for vector in (order, targets)
        for label in vector
    ):
        raise ValueError("Use integer labels or string labels consistently.")
    indices = {label: i for i, label in enumerate(order)}
    if len(indices) != columns or any(label not in indices for label in targets):
        raise ValueError("Class labels must be unique and include every target.")
    selected = [indices[label] for label in targets]
    observed = data[np.arange(rows), selected]
    baseline = null[selected]
    if (observed == 0).any() or (baseline == 0).any():
        raise ValueError("Mean true-label probabilities must be positive.")
    return np.log2(observed) - np.log2(baseline)


def select_subset(initial_scores: ArrayLike, size: int, *, seed: int) -> np.ndarray:
    """Sample training indices without replacement, favoring lower initial scores.

    Each draw weights remaining samples by the original maximum score minus
    their score. The highest scores have zero weight. There is no uniform fallback.

    Args:
        initial_scores: One finite pointwise score per training sample computed
            from an ensemble of untrained random initializations.
        size: Positive number of distinct samples to draw.
        seed: Nonnegative integer seed for a local NumPy generator.

    Returns:
        Indices in draw order.

    Raises:
        ValueError: If scores, size, or seed are invalid, all scores are equal,
            or fewer than ``size`` samples have positive weight.
    """
    scores = np.asarray(initial_scores)
    if scores.ndim != 1 or not scores.size or scores.dtype.kind not in "iuf":
        raise ValueError("Provide a nonempty vector of real scores.")
    scores = scores.astype(float, copy=False)
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
        raise ValueError("Size must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    # Rescale before subtraction to avoid overflow for opposite signs.
    scale = np.max(np.abs(scores))
    if scale:
        scores = scores / scale
    weights = scores.max() - scores
    if not weights.any():
        raise ValueError("Identical scores give zero total weight.")
    if np.count_nonzero(weights) < size:
        raise ValueError("Too few samples have positive weight for this subset size.")
    return np.random.default_rng(seed).choice(
        scores.size, size=size, replace=False, p=weights / weights.sum()
    )


def null_circuit(num_qubits: int, *, state: str = "hadamard") -> QuantumCircuit:
    """Prepare a fixed input for a feature map followed by a separate ansatz.

    Replace only the initial data encoding. Append the same ansatz and use the
    same readout and class ordering. Neither pure state guarantees uniform output.
    This construction does not remove later data re-uploading gates.

    Args:
        num_qubits: Positive width of the encoding.
        state: Use ``"hadamard"`` for a product of plus states or ``"zero"``
            for the computational zero state.

    Returns:
        A fresh parameter-free circuit without measurements.

    Raises:
        ValueError: If the width or state name is invalid.
    """
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, Integral) or num_qubits < 1:
        raise ValueError("The number of qubits must be a positive integer.")
    circuit = QuantumCircuit(int(num_qubits))
    if state == "hadamard":
        circuit.h(range(num_qubits))
    elif state != "zero":
        raise ValueError("Choose 'hadamard' or 'zero' for the null state.")
    return circuit
