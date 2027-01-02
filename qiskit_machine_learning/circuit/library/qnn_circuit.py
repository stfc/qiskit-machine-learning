# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2023, 2026.
# (C) Copyright UKRI-STFC (Hartree Centre) 2024, 2027.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""The QNN circuit."""

from __future__ import annotations

from qiskit.circuit import QuantumCircuit

from ...utils import derive_num_qubits_feature_map_ansatz


def qnn_circuit(
    *,
    feature_map: QuantumCircuit | None = None,
    ansatz: QuantumCircuit | None = None,
):
    """
    The qnn_circuit creates a QuantumCircuit that is a composition of a feature map
    and an ansatz circuit. Also returned are the feature map and ansatz parameters for
    use for inputs and weights as needed for a neural network, such as
    :class:`~qiskit_machine_learning.neural_networks.SamplerQNN`.

    Supply a feature map, an ansatz, or both. If both are provided, they must have
    the same number of qubits. The supplied circuit determines the width of any
    default circuit.

    Example:

    .. code-block:: python

        from qiskit.circuit.library import zz_feature_map
        from qiskit_machine_learning.circuit.library import qnn_circuit
        qnn_qc, fm_params, anz_params = qnn_circuit(feature_map=zz_feature_map(2))
        qnn_qc.draw(fold=60)
        #      ┌───┐┌─────────────┐     »
        # q_0: ┤ H ├┤ P(2.0*x[0]) ├──■──»
        #      ├───┤├─────────────┤┌─┴─┐»
        # q_1: ┤ H ├┤ P(2.0*x[1]) ├┤ X ├»
        #      └───┘└─────────────┘└───┘»
        # «                                          ┌───┐»
        # «q_0: ──────────────────────────────────■──┤ H ├»
        # «     ┌──────────────────────────────┐┌─┴─┐├───┤»
        # «q_1: ┤ P(2.0*(x[0] - π)*(x[1] - π)) ├┤ X ├┤ H ├»
        # «     └──────────────────────────────┘└───┘└───┘»
        # «     ┌─────────────┐                                     »
        # «q_0: ┤ P(2.0*x[0]) ├──■──────────────────────────────────»
        # «     ├─────────────┤┌─┴─┐┌──────────────────────────────┐»
        # «q_1: ┤ P(2.0*x[1]) ├┤ X ├┤ P(2.0*(x[0] - π)*(x[1] - π)) ├»
        # «     └─────────────┘└───┘└──────────────────────────────┘»
        # «          ┌──────────┐     ┌──────────┐     ┌──────────┐»
        # «q_0: ──■──┤ Ry(θ[0]) ├──■──┤ Ry(θ[2]) ├──■──┤ Ry(θ[4]) ├»
        # «     ┌─┴─┐├──────────┤┌─┴─┐├──────────┤┌─┴─┐├──────────┤»
        # «q_1: ┤ X ├┤ Ry(θ[1]) ├┤ X ├┤ Ry(θ[3]) ├┤ X ├┤ Ry(θ[5]) ├»
        # «     └───┘└──────────┘└───┘└──────────┘└───┘└──────────┘»
        # «          ┌──────────┐
        # «q_0: ──■──┤ Ry(θ[6]) ├
        # «     ┌─┴─┐├──────────┤
        # «q_1: ┤ X ├┤ Ry(θ[7]) ├
        # «     └───┘└──────────┘
        print(fm_params)
        # ParameterView([ParameterVectorElement(x[0]), ParameterVectorElement(x[1])])
        print(anz_params)
        # ParameterView([ParameterVectorElement(θ[0]), ParameterVectorElement(θ[1]),
        #                ParameterVectorElement(θ[2]), ParameterVectorElement(θ[3]),
        #                ParameterVectorElement(θ[4]), ParameterVectorElement(θ[5]),
        #                ParameterVectorElement(θ[6]), ParameterVectorElement(θ[7])])

    Args:
        feature_map: The circuit that encodes the input. If omitted, use
            :func:`~qiskit.circuit.library.z_feature_map` for one qubit or
            :func:`~qiskit.circuit.library.zz_feature_map` otherwise.
        ansatz: The trainable circuit. Defaults to
            :func:`~qiskit.circuit.library.real_amplitudes`.

    Returns:
        The composed feature map and ansatz circuit, the feature map parameters and the
        ansatz parameters.

    Raises:
        QiskitMachineLearningError: If neither circuit is supplied or their qubit counts
            disagree.
    """
    num_qubits, feature_map, ansatz = derive_num_qubits_feature_map_ansatz(
        feature_map=feature_map, ansatz=ansatz
    )
    qc = QuantumCircuit(num_qubits)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)
    return qc, feature_map.parameters, ansatz.parameters
