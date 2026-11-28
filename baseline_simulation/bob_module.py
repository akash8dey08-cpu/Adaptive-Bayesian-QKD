import numpy as np
from qiskit_aer import Aer


def generate_bases(n):
    return np.random.randint(2, size=n)


def measure_qubits(circuits, bases):

    backend = Aer.get_backend('aer_simulator')

    measured_circuits = []

    #Prepare all circuits
    for i in range(len(circuits)):

        qc = circuits[i].copy()

        # Bob applies measurement basis
        if bases[i] == 1:
            qc.h(0)

        # Measure qubit
        qc.measure(0, 0)

        measured_circuits.append(qc)

    #Execute ALL circuits together
    job = backend.run(measured_circuits, shots=1)

    result = job.result()

    #Extract results
    results = []

    for i in range(len(measured_circuits)):

        counts = result.get_counts(i)

        measured_bit = int(list(counts.keys())[0])

        results.append(measured_bit)

    return results