Qiskit Machine Learning v0.10 Migration Guide
=============================================

Qiskit Machine Learning 0.10.0 requires Python 3.11 or later and Qiskit 2.x.

Specifying circuit width
------------------------

In 0.9, ``VQC(num_qubits=2)`` built a two-qubit feature map and ansatz.
In 0.10, pass the feature map directly. The classifier uses its width to
build the default ansatz.

.. code-block:: python

    from qiskit.circuit.library import zz_feature_map
    from qiskit_machine_learning.algorithms import VQC

    classifier = VQC(feature_map=zz_feature_map(2))

The same change applies to :class:`~qiskit_machine_learning.algorithms.VQR`,
:func:`~qiskit_machine_learning.circuit.library.qnn_circuit` and
:func:`~qiskit_machine_learning.utils.derive_num_qubits_feature_map_ansatz`.
All four APIs now take keyword arguments only. For example, replace
``VQC(None, my_map)`` with ``VQC(feature_map=my_map)``.

You can also pass just an ``ansatz`` to use the default feature map. If you
supply both circuits, their qubit counts must match. The library no longer
pads the smaller circuit.

Passing circuits and states to a QNN
------------------------------------

If all your samples use the same feature map, you can keep passing numeric
data as before. If each sample needs a different circuit, pass the shared
ansatz to :class:`~qiskit_machine_learning.neural_networks.EstimatorQNN` or
:class:`~qiskit_machine_learning.neural_networks.SamplerQNN` and leave
``input_params`` unset.

Here we prepare three inputs in different ways and apply the same rotation
to each one. The estimator returns one expectation value per sample.

.. doctest::

    >>> from qiskit import QuantumCircuit
    >>> from qiskit.circuit import Parameter
    >>> from qiskit.circuit.library import zz_feature_map
    >>> from qiskit.quantum_info import Statevector
    >>> from qiskit_machine_learning.neural_networks import EstimatorQNN, SamplerQNN
    >>> bell = QuantumCircuit(2)
    >>> _ = bell.h(0)
    >>> _ = bell.cx(0, 1)
    >>> samples = [bell, (zz_feature_map(2), [0.2, 0.7]), Statevector.from_label("01")]
    >>> theta = Parameter("theta")
    >>> ansatz = QuantumCircuit(2)
    >>> _ = ansatz.ry(theta, 0)
    >>> qnn = EstimatorQNN(circuit=ansatz, weight_params=[theta])
    >>> qnn.forward(samples, weights=[0.4]).shape
    (3, 1)

To get the probabilities of the four possible outcomes instead, use the
same inputs with ``SamplerQNN``.

.. doctest::

    >>> sampler = SamplerQNN(circuit=ansatz, weight_params=[theta])
    >>> sampler.forward(samples, weights=[0.4]).shape
    (3, 4)

All samples must have the same number of qubits as the ansatz. You can also
pass a ``DensityMatrix``. Use unitary circuits without measurements and bind
their parameters in advance or pass a ``(circuit, parameter_values)`` pair.
Only the shared weights receive gradients. With
:class:`~qiskit_machine_learning.connectors.TorchConnector`, pass the same
batch directly to the model.

For a hardware target, pass the logical circuits and give the QNN a
``pass_manager`` so it can transpile each preparation together with the ansatz.

Reading Pegasos predictions
---------------------------

If you used :class:`~qiskit_machine_learning.algorithms.PegasosQSVC` in 0.9,
remove any workaround that swapped the columns of ``predict_proba``. They now
follow the sorted labels in ``classes_``. Positive ``decision_function`` scores
favor ``classes_[1]``. Negate the scores if you need the previous sign
convention. The labels returned by ``predict`` are unchanged.

Training kernels and selecting samples
--------------------------------------

* Use ``PegasosQKA`` to train a quantum kernel and a classifier together.
  To evaluate a trainable fidelity kernel with different parameter values
  on each side, pass ``x_parameters`` and ``y_parameters`` to ``evaluate``.
* To avoid computing the full kernel matrix at each step, use
  :class:`~qiskit_machine_learning.utils.loss_functions.BatchedSubKernelSVCLoss`
  with ``sub_kernel_size``. Each training fold must contain exactly two classes.
  Tutorial 14 in the :doc:`tutorial gallery </tutorials/index>`
  shows how to use it with ``CovariantFeatureMap``.
* To choose a smaller training set before fitting a classifier, use
  :mod:`qiskit_machine_learning.utils.v_information`. Use ``null_circuit``
  to prepare a fixed reference input. Compare class probabilities for each
  labeled training example with those for the reference using
  ``pointwise_information``. Then call ``select_subset`` to sample without
  replacement, giving more weight to lower scores.
