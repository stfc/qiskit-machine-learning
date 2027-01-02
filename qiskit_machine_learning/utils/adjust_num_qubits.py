# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2022, 2026.
# (C) Copyright UKRI-STFC (Hartree Centre) 2024, 2027.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Determine the number of qubits used by a circuit."""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes, z_feature_map, zz_feature_map

from ..exceptions import QiskitMachineLearningError


def _num_virtual_qubits(circuit: QuantumCircuit) -> int:
    """Return the input width, excluding ancillas added by transpilation."""
    if circuit.layout is None:
        return circuit.num_qubits
    return len(circuit.layout.final_index_layout(filter_ancillas=True))


def derive_num_qubits_feature_map_ansatz(
    *,
    feature_map: QuantumCircuit | None = None,
    ansatz: QuantumCircuit | None = None,
) -> tuple[int, QuantumCircuit, QuantumCircuit]:
    """
    Derive the number of qubits and construct any missing circuits.

    Supply at least one circuit. If both are given, their qubit counts must agree.
    If the feature map is omitted, use
    :func:`~qiskit.circuit.library.z_feature_map` for one qubit or
    :func:`~qiskit.circuit.library.zz_feature_map` otherwise. The default ansatz is
    :func:`~qiskit.circuit.library.real_amplitudes`.

    Args:
        feature_map: A feature map.
        ansatz: An ansatz.

    Returns:
        A tuple of number of qubits, feature map, and ansatz.

    Raises:
        QiskitMachineLearningError: If no argument is supplied or the qubit counts disagree.
    """
    if feature_map is None:
        if ansatz is None:
            raise QiskitMachineLearningError("Provide a feature map or an ansatz.")
        width = ansatz.num_qubits
        feature_map = z_feature_map(width) if width == 1 else zz_feature_map(width)
    elif ansatz is not None and feature_map.num_qubits != ansatz.num_qubits:
        raise QiskitMachineLearningError(
            "The feature map and ansatz must have the same number of qubits "
            f"(feature_map={feature_map.num_qubits}, ansatz={ansatz.num_qubits})."
        )

    if ansatz is None:
        ansatz = real_amplitudes(feature_map.num_qubits)

    return feature_map.num_qubits, feature_map, ansatz
