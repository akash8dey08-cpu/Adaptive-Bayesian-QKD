import numpy as np
from qiskit_aer import Aer
from qiskit import QuantumCircuit

def generate_eve_bases(n):
    return np.random.randint(2, size=n)

def eve_intercept(circuits, eve_bases):

    backend = Aer.get_backend('aer_simulator')

    measured_circuits = []

    for i in range(len(circuits)):

        qc = circuits[i].copy()

        if eve_bases[i] == 1:
            qc.h(0)

        qc.measure(0, 0)

        measured_circuits.append(qc)

    job = backend.run(measured_circuits, shots=1)

    result = job.result()

    new_circuits = []

    for i in range(len(measured_circuits)):

        counts = result.get_counts(i)

        measured_bit = int(list(counts.keys())[0])

        new_qc = QuantumCircuit(1, 1)

        if measured_bit == 1:
            new_qc.x(0)

        if eve_bases[i] == 1:
            new_qc.h(0)

        new_circuits.append(new_qc)

    return new_circuits