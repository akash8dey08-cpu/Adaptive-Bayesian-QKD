import os
from alice_module import prepare_qubits
from bob_module import generate_bases, measure_qubits
from analysis_module import plot_keylength_vs_n, plot_qber_histogram, plot_qber_vs_n, plot_simulated_vs_theoretical_qber, sift_key
from eve_module import generate_eve_bases, eve_intercept
from analysis_module import calculate_qber
from analysis_module import run_experiment, plot_qber_vs_eve
from analysis_module import plot_skr_vs_noise
import numpy as np
from analysis_module import plot_skr_heatmap, calculate_skr
from analysis_module import plot_qber_vs_noise_with_readout_error
from analysis_module import plot_qber_asymmetry_amplitude_damping

def measure_qubits_with_readout_error(circuits, bases, readout_error_prob, measure_qubits_func):
    """Wraps standard measurement to inject classical detector error."""
    ideal_results = measure_qubits_func(circuits, bases)
    
    noisy_results = []
    for bit in ideal_results:
        # Simulate detector clicking the wrong value
        if np.random.rand() < readout_error_prob:
            noisy_results.append(1 - bit)
        else:
            noisy_results.append(bit)
            
    return noisy_results

def transmit(circuits, eve=False):
    if eve:
        eve_bases = generate_eve_bases(len(circuits))
        return eve_intercept(circuits, eve_bases)
    else:
        return circuits

def transmit_with_depolarizing_noise(circuits, noise_prob=0.0):
    """Simulates a quantum channel applying standard depolarizing noise."""
    noisy_circuits = []
    
    for qc in circuits:
        new_qc = qc.copy()
        
        # Standard Depolarizing Channel: probability p of random Pauli error
        if np.random.rand() < noise_prob:
            error_type = np.random.choice(['x', 'y', 'z'])
            if error_type == 'x':
                new_qc.x(0)
            elif error_type == 'y':
                new_qc.y(0)
            elif error_type == 'z':
                new_qc.z(0)
                
        noisy_circuits.append(new_qc)
        
    return noisy_circuits

def transmit_with_amplitude_damping(circuits, gamma=0.0):
    """Simulates amplitude damping (energy relaxation to |0>)."""
    noisy_circuits = []
    
    for qc in circuits:
        new_qc = qc.copy()
        
        # With probability gamma, the qubit loses energy and relaxes to |0>
        # Qiskit's reset gate mathematically replicates this collapse.
        if np.random.rand() < gamma:
            new_qc.reset(0)
            
        noisy_circuits.append(new_qc)
        
    return noisy_circuits


def main():
    n = 10  # number of qubits 
    eve_present = False

    #get alices data
    alice_bits, alice_bases, alice_circuits = prepare_qubits(n)

    # Sanity check
    assert len(alice_bits) == len(alice_bases)

    
    # Convert bases to readable symbols
    basis_symbols = ['+' if b == 0 else '×' for b in alice_bases]

    # Print outputs
    print("Alice Bits:   ", alice_bits)
    print("Alice Bases:  ", basis_symbols)

    print("\nSample Circuits:\n")

    # Print first 3 circuits
    for i in range(min(3, n)):
        print(f"Qubit {i}:")
        print(alice_circuits[i].draw())
        print("-" * 30)

    received_circuits = transmit(alice_circuits, eve=eve_present)

    print("Transmission Complete")
    print("Qubits sent:     ", len(alice_circuits))
    print("Qubits received: ", len(received_circuits))
    
    # Step 6 — Bob
    bob_bases = generate_bases(n)
    bob_results = measure_qubits(received_circuits, bob_bases)

    basis_symbols = ['+' if b == 0 else '×' for b in bob_bases]

    print("Bob Bases:   ", basis_symbols)
    print("Bob Results: ", bob_results)

    for i in range(10):
        print(f"Alice: {alice_bits[i]} | Bob: {bob_results[i]}")

    alice_key,bob_key = sift_key(alice_bits,alice_bases,bob_bases,bob_results)

    print("\nSifted Key (Alice):", alice_key)
    print("Sifted Key (Bob):  ", bob_key)

    matching = sum([1 for i in range(len(alice_bases)) if alice_bases[i] == bob_bases[i]])
    print(f"\nMatching bases: {matching} / {len(alice_bases)}")

    for i in range(min(10, len(alice_key))):
       print(f"Alice: {alice_key[i]} | Bob: {bob_key[i]}")

    qber = calculate_qber(alice_key, bob_key)
    print(f"\nQBER: {qber:.4f}")

    print(f"Key Length: {len(alice_key)}")

    errors = sum(1 for i in range(len(alice_key)) if alice_key[i] != bob_key[i])
    print(f"Errors: {errors}")

    n = 50
    trials = 10

    eve_probs = [0, 0.25, 0.5, 0.75, 1.0]
    qber_values = []

    for p in eve_probs:
        print(f"Running for Eve probability = {p}")
    
        avg_qber = run_experiment(
            n,p,trials,
            prepare_qubits,
            transmit,
            generate_bases,
            measure_qubits,
            sift_key,
            calculate_qber
        )

        qber_values.append(avg_qber)

    plot_qber_vs_eve(eve_probs, qber_values)

    # n_values = [10, 50, 100, 200, 500]
    n_values=[10, 50, 100, 200, 500]
    qber_values = []

    # close the existing graph to see the next one 
    
    for n in n_values:
        print(f"Running for n value = {n}")

        avg_qber = run_experiment(
            n, eve_probability=1.0, trials=10,
            prepare_qubits=prepare_qubits,
            transmit=transmit,
            generate_bases=generate_bases,
            measure_qubits=measure_qubits,
            sift_key=sift_key,
            calculate_qber=calculate_qber
        )
        qber_values.append(avg_qber)

    plot_qber_vs_n(n_values, qber_values)

    plot_keylength_vs_n(
    n_values=n_values,
    prepare_qubits=prepare_qubits,
    transmit=transmit,
    generate_bases=generate_bases,
    measure_qubits=measure_qubits,
    sift_key=sift_key,
    trials=20,
    eve_probability=0.0
)
    
    plot_simulated_vs_theoretical_qber(
    n_values=n_values,
    prepare_qubits=prepare_qubits,
    transmit=transmit,
    generate_bases=generate_bases,
    measure_qubits=measure_qubits,
    sift_key=sift_key,
    calculate_qber=calculate_qber,
    trials=50
)
    
plot_qber_histogram(
    n=100,
    trials=200,
    prepare_qubits=prepare_qubits,
    transmit=transmit,
    generate_bases=generate_bases,
    measure_qubits=measure_qubits,
    sift_key=sift_key,
    calculate_qber=calculate_qber,
    eve_probability=1.0
)


# ---------------- FIGURE 1: SKR vs NOISE ----------------
print("\n--- Generating Figure 1: SKR vs Channel Noise ---")
# Test across a spectrum of noise from 0% to 20%
noise_probabilities = np.linspace(0.0, 0.20, 15) 

plot_skr_vs_noise(
    noise_probs=noise_probabilities,
    n=200,          # High qubit count for statistical stability
    trials=20,      
    prepare_qubits=prepare_qubits,
    transmit_noise=transmit_with_depolarizing_noise,
    generate_bases=generate_bases,
    measure_qubits=measure_qubits,
    sift_key=sift_key,
    calculate_qber=calculate_qber
)

# ---------------- FIGURE 4: 2D HEATMAP ----------------
print("\n--- Generating Figure 4: 2D Heatmap ---")

# Define phase space grid (10x10 resolution)
grid_noise = np.linspace(0.0, 0.15, 10)     # Channel noise from 0% to 15%
grid_readout = np.linspace(0.0, 0.10, 10)   # Detector error from 0% to 10%

# Lambda wrapper to fit the expected function signature in plot_skr_heatmap
def bob_measurement_wrapper(circuits, bases, r_err):
    return measure_qubits_with_readout_error(circuits, bases, r_err, measure_qubits)

plot_skr_heatmap(
    noise_probs=grid_noise,
    readout_errors=grid_readout,
    n=150,           # Keep moderate to balance speed and accuracy
    trials=15,       # 15 trials per grid cell
    prepare_qubits=prepare_qubits,
    transmit_noise=transmit_with_depolarizing_noise, # Required from Figure 1 setup
    generate_bases=generate_bases,
    measure_qubits_with_error=bob_measurement_wrapper,
    sift_key=sift_key,
    calculate_qber=calculate_qber,
    calculate_skr=calculate_skr
)

# ---------------- FIGURE 3: INTERACTING ERROR SOURCES ----------------
print("\n--- Generating Figure 3: Interacting Error Sources ---")

noise_sweep = np.linspace(0.0, 0.15, 12)  # Sweep channel noise 0% to 15%
readout_levels = [0.0, 0.02, 0.05]        # Ideal, 2% error, and 5% error detectors

# Lambda wrapper to fit the expected function signature
def bob_measurement_wrapper(circuits, bases, r_err):
    return measure_qubits_with_readout_error(circuits, bases, r_err, measure_qubits)

plot_qber_vs_noise_with_readout_error(
    noise_probs=noise_sweep,
    readout_error_levels=readout_levels,
    n=200,          # High qubit count for smooth curves
    trials=20,      
    prepare_qubits=prepare_qubits,
    transmit_noise=transmit_with_depolarizing_noise,
    generate_bases=generate_bases,
    measure_qubits_with_error=bob_measurement_wrapper,
    sift_key=sift_key,
    calculate_qber=calculate_qber
)

# ---------------- FIGURE 2: ASYMMETRIC ERROR UNDER DAMPING ----------------
print("\n--- Generating Figure 2: Basis-Dependent Asymmetry ---")

# Sweep gamma from 0 to 50% loss
gamma_probabilities = np.linspace(0.0, 0.50, 15)

plot_qber_asymmetry_amplitude_damping(
    gamma_probs=gamma_probabilities,
    n=200,          
    trials=20,      
    prepare_qubits=prepare_qubits,
    transmit_damping=transmit_with_amplitude_damping,
    generate_bases=generate_bases,
    measure_qubits=measure_qubits,
    calculate_qber=calculate_qber
)

if __name__ == "__main__":
    main()
    os._exit(0)