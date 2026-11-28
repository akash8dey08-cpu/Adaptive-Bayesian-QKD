import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

def sift_key(alice_bits, alice_bases, bob_bases, bob_results):
    sifted_key_alice = []
    sifted_key_bob = []

    for i in range(len(alice_bits)):
        if alice_bases[i] == bob_bases[i]:
            sifted_key_alice.append(int(alice_bits[i]))
            sifted_key_bob.append(int(bob_results[i]))

    return sifted_key_alice, sifted_key_bob

def calculate_qber(alice_key, bob_key):
    errors = 0

    for i in range(len(alice_key)):
        if alice_key[i] != bob_key[i]:
            errors += 1

    if len(alice_key) == 0:
        return 0  

    qber = errors / len(alice_key)
    return qber

def run_experiment(n, eve_probability, trials,
                   prepare_qubits, transmit,
                   generate_bases, measure_qubits,
                   sift_key, calculate_qber):

    qber_list = []

    for _ in range(trials):

        # Alice
        alice_bits, alice_bases, alice_circuits = prepare_qubits(n)

        #Eve
        eve_present = np.random.rand() < eve_probability

        # Channel
        received_circuits = transmit(alice_circuits, eve=eve_present)

        # Bob
        bob_bases = generate_bases(n)
        bob_results = measure_qubits(received_circuits, bob_bases)

        # Sift
        alice_key, bob_key = sift_key(
            alice_bits, alice_bases, bob_bases, bob_results
        )

        # QBER
        qber = calculate_qber(alice_key, bob_key)
        qber_list.append(qber)

    return np.mean(qber_list)

def plot_qber_vs_eve(eve_probs, qber_values):
    plt.figure()
    plt.plot(eve_probs, qber_values, marker='o')
    plt.xlabel("Eavesdropping Probability")
    plt.ylabel("QBER")
    plt.title("QBER vs Eavesdropping Probability")
    plt.grid()
    plt.savefig("qber_vs_eve.png")
    plt.close('all')
    
def plot_qber_vs_n(n_values, qber_values):
    plt.figure()
    plt.plot(n_values, qber_values, marker='o')
    plt.xlabel("Number of Qubits (n)")
    plt.ylabel("QBER")
    plt.title("QBER vs Number of Qubits")
    # plt.xscale('log')
    plt.grid()
    plt.savefig("qber_vs_n.png")
    plt.close()
    plt.close('all')

def plot_keylength_vs_n(
    n_values,
    prepare_qubits,
    transmit,
    generate_bases,
    measure_qubits,
    sift_key,
    trials=20,
    eve_probability=0.0
):

    avg_key_lengths = []

    for n in n_values:

        print(f"Running experiment for n = {n}")

        key_lengths = []

        for _ in range(trials):

            # Alice
            alice_bits, alice_bases, alice_circuits = prepare_qubits(n)

            # Channel
            eve_present = np.random.rand() < eve_probability

            received_circuits = transmit(
                alice_circuits,
                eve=eve_present
            )

            # Bob
            bob_bases = generate_bases(n)

            bob_results = measure_qubits(
                received_circuits,
                bob_bases
            )

            # Sifting
            alice_key, bob_key = sift_key(
                alice_bits,
                alice_bases,
                bob_bases,
                bob_results
            )

            # Store sifted key length
            key_lengths.append(len(alice_key))

        avg_length = np.mean(key_lengths)

        avg_key_lengths.append(avg_length)

    # ---------------- GRAPH ----------------

    plt.figure(figsize=(8,5))

    plt.plot(
        n_values,
        avg_key_lengths,
        marker='o',
        label='Simulated Key Length'
    )

    # Theoretical line
    theoretical_lengths = [n / 2 for n in n_values]

    plt.plot(
        n_values,
        theoretical_lengths,
        linestyle='--',
        label='Theoretical L = n/2'
    )

    plt.xlabel("Number of Qubits (n)")
    plt.ylabel("Average Sifted Key Length")

    plt.title("Key Length vs Number of Qubits")

    plt.grid(True)

    plt.legend()

    plt.savefig("keylength_vs_n.png")

    plt.close()

    print("\nGraph saved as keylength_vs_n.png")


def plot_simulated_vs_theoretical_qber(
    n_values,
    prepare_qubits,
    transmit,
    generate_bases,
    measure_qubits,
    sift_key,
    calculate_qber,
    trials=50
):

    simulated_qber = []

    theoretical_qber = []

    for n in n_values:

        print(f"Running experiment for n = {n}")

        qber_list = []

        for _ in range(trials):

            # Alice
            alice_bits, alice_bases, alice_circuits = prepare_qubits(n)

            # Eve always present
            received_circuits = transmit(
                alice_circuits,
                eve=True
            )

            # Bob
            bob_bases = generate_bases(n)

            bob_results = measure_qubits(
                received_circuits,
                bob_bases
            )

            # Sifting
            alice_key, bob_key = sift_key(
                alice_bits,
                alice_bases,
                bob_bases,
                bob_results
            )

            # QBER
            qber = calculate_qber(
                alice_key,
                bob_key
            )

            qber_list.append(qber)

        avg_qber = np.mean(qber_list)

        simulated_qber.append(avg_qber)

        # BB84 theoretical QBER under intercept-resend
        theoretical_qber.append(0.25)

    # ---------------- GRAPH ----------------

    plt.figure(figsize=(8,5))

    # Simulated
    plt.plot(
        n_values,
        simulated_qber,
        marker='o',
        label='Simulated QBER'
    )

    # Theoretical
    plt.plot(
        n_values,
        theoretical_qber,
        linestyle='--',
        label='Theoretical QBER = 25%'
    )

    plt.xlabel("Number of Qubits (n)")
    plt.ylabel("QBER")

    plt.title("Simulated vs Theoretical QBER")

    plt.grid(True)

    plt.legend()

    plt.savefig("simulated_vs_theoretical_qber.png")

    plt.close()

    print("\nGraph saved as simulated_vs_theoretical_qber.png")

def plot_qber_histogram(
    n,
    trials,
    prepare_qubits,
    transmit,
    generate_bases,
    measure_qubits,
    sift_key,
    calculate_qber,
    eve_probability=1.0
):

    qber_values = []

    print(f"Running {trials} trials for QBER histogram...")

    for _ in range(trials):

        # Alice
        alice_bits, alice_bases, alice_circuits = prepare_qubits(n)

        # Channel
        eve_present = np.random.rand() < eve_probability

        received_circuits = transmit(
            alice_circuits,
            eve=eve_present
        )

        # Bob
        bob_bases = generate_bases(n)

        bob_results = measure_qubits(
            received_circuits,
            bob_bases
        )

        # Sifting
        alice_key, bob_key = sift_key(
            alice_bits,
            alice_bases,
            bob_bases,
            bob_results
        )

        # QBER
        qber = calculate_qber(
            alice_key,
            bob_key
        )

        qber_values.append(qber)

    # ---------------- HISTOGRAM ----------------

    plt.figure(figsize=(8,5))

    plt.hist(
        qber_values,
        bins=15
    )

    # Theoretical QBER line
    plt.axvline(
        x=0.25,
        linestyle='--',
        label='Theoretical QBER = 25%'
    )

    plt.xlabel("QBER")
    plt.ylabel("Frequency")

    plt.title("Histogram of QBER Values")

    plt.grid(True)

    plt.legend()

    plt.savefig("qber_histogram.png")

    plt.close()

    print("\nHistogram saved as qber_histogram.png")

def binary_entropy(p):
    
    if p <= 0 or p >= 1:
        return 0.0
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)

def calculate_skr(qber, f=1.15):
    
    if qber >= 0.5:
        return 0.0
    
    h2 = binary_entropy(qber)
    
    # R = 1 - Privacy Amplification - Error Correction
    r = 1 - h2 - (f * h2)
    return max(0.0, r)

def plot_skr_vs_noise(
    noise_probs,
    n, 
    trials,
    prepare_qubits, 
    transmit_noise,
    generate_bases, 
    measure_qubits,
    sift_key, 
    calculate_qber
):
    skr_values = []

    for p in noise_probs:
        print(f"Running SKR simulation for noise probability = {p}")
        qber_list = []

        for _ in range(trials):
            # Alice
            alice_bits, alice_bases, alice_circuits = prepare_qubits(n)

            # Noisy Channel
            received_circuits = transmit_noise(alice_circuits, noise_prob=p)

            # Bob
            bob_bases = generate_bases(n)
            bob_results = measure_qubits(received_circuits, bob_bases)

            # Sifting & QBER
            alice_key, bob_key = sift_key(alice_bits, alice_bases, bob_bases, bob_results)
            qber = calculate_qber(alice_key, bob_key)
            qber_list.append(qber)

        # Average QBER across trials to find theoretical SKR
        avg_qber = np.mean(qber_list)
        skr = calculate_skr(avg_qber)
        skr_values.append(skr)

    # ---------------- GRAPH ----------------
    plt.figure(figsize=(8, 5))
    plt.plot(noise_probs, skr_values, marker='o', label='Simulated SKR', color='blue')
    plt.axhline(y=0, color='red', linestyle='--', label='Security Threshold (R=0)')
    
    plt.xlabel("Depolarizing Noise Probability (p)")
    plt.ylabel("Secret Key Rate (bits/sifted qubit)")
    plt.title("Asymptotic Secret Key Rate vs. Channel Noise")
    plt.grid(True)
    plt.legend()
    
    plt.savefig("skr_vs_noise.png")
    plt.close('all')
    print("\nGraph saved as skr_vs_noise.png")

def plot_skr_heatmap(
    noise_probs,
    readout_errors,
    n,
    trials,
    prepare_qubits,
    transmit_noise,
    generate_bases,
    measure_qubits_with_error,
    sift_key,
    calculate_qber,
    calculate_skr
):
    import matplotlib.lines as mlines
    
    # 2D array to store SKR values (Z-axis)
    Z_skr = np.zeros((len(readout_errors), len(noise_probs)))
    
    for i, r_err in enumerate(readout_errors):
        print(f"Generating heatmap row {i+1}/{len(readout_errors)} (Readout Error: {r_err:.2f})")
        
        for j, p_noise in enumerate(noise_probs):
            qber_list = []
            
            for _ in range(trials):
                # Alice
                alice_bits, alice_bases, alice_circuits = prepare_qubits(n)
                
                # Noisy Channel
                received_circuits = transmit_noise(alice_circuits, noise_prob=p_noise)
                
                # Bob (with noisy detectors)
                bob_bases = generate_bases(n)
                bob_results = measure_qubits_with_error(received_circuits, bob_bases, r_err)
                
                # Sifting & QBER
                alice_key, bob_key = sift_key(alice_bits, alice_bases, bob_bases, bob_results)
                qber = calculate_qber(alice_key, bob_key)
                qber_list.append(qber)
            
            # Calculate SKR from average QBER
            avg_qber = np.mean(qber_list)
            Z_skr[i, j] = calculate_skr(avg_qber)
            
    # ---------------- GRAPH ----------------
    plt.figure(figsize=(9, 6))
    
    # Create grid
    X, Y = np.meshgrid(noise_probs, readout_errors)
    
    # Generate filled contours (the heatmap)
    cp = plt.contourf(X, Y, Z_skr, levels=25, cmap='viridis')
    plt.colorbar(cp, label='Secret Key Rate (bits/sifted qubit)')
    
    # Draw the critical Security Threshold line where SKR hits ~0
    if np.min(Z_skr) <= 0.01:
        plt.contour(X, Y, Z_skr, levels=[0.005], colors='red', linewidths=2, linestyles='dashed')
        
    plt.xlabel("Channel Depolarizing Noise (p)")
    plt.ylabel("Detector Readout Error Rate")
    plt.title("2D Phase Space: Secure Operating Regime")
    
    
    threshold_line = mlines.Line2D([], [], color='red', lw=2, linestyle='dashed', label='Security Threshold (R=0)')
    plt.legend(handles=[threshold_line], loc='upper right')
    
    plt.tight_layout()
    plt.savefig("skr_heatmap.png")
    plt.close('all')
    print("\nHeatmap saved as skr_heatmap.png")

def plot_qber_vs_noise_with_readout_error(
    noise_probs,
    readout_error_levels,
    n,
    trials,
    prepare_qubits,
    transmit_noise,
    generate_bases,
    measure_qubits_with_error,
    sift_key,
    calculate_qber
):
    plt.figure(figsize=(9, 6))
    
    
    colors = ['blue', 'green', 'orange', 'purple']
    markers = ['o', 's', '^', 'D']
    
    for idx, r_err in enumerate(readout_error_levels):
        print(f"Generating curve for Readout Error = {r_err*100:.1f}%")
        
        qber_curve = []
        
        for p_noise in noise_probs:
            qber_list = []
            
            for _ in range(trials):
                # Alice
                alice_bits, alice_bases, alice_circuits = prepare_qubits(n)
                
                # Channel Noise
                received_circuits = transmit_noise(alice_circuits, noise_prob=p_noise)
                
                # Bob (with hardware readout error)
                bob_bases = generate_bases(n)
                bob_results = measure_qubits_with_error(received_circuits, bob_bases, r_err)
                
                # Sifting & QBER
                alice_key, bob_key = sift_key(alice_bits, alice_bases, bob_bases, bob_results)
                qber = calculate_qber(alice_key, bob_key)
                qber_list.append(qber)
                
            # Average QBER for this specific noise + readout error combination
            avg_qber = np.mean(qber_list)
            qber_curve.append(avg_qber)
            
        
        plt.plot(
            noise_probs, 
            qber_curve, 
            marker=markers[idx % len(markers)], 
            color=colors[idx % len(colors)],
            label=f'Readout Error: {r_err*100:.1f}%'
        )

    
    plt.axhline(y=0.11, color='red', linestyle='--', linewidth=2, label='Security Abort Threshold (11%)')
    
    plt.xlabel("Channel Depolarizing Noise Probability (p)")
    plt.ylabel("Total Observed QBER")
    plt.title("Compounding Error Sources: Channel Noise vs. Detector Error")
    
    plt.grid(True)
    plt.legend()
    
    plt.savefig("qber_vs_interacting_noise.png")
    plt.close('all')
    print("\nGraph saved as qber_vs_interacting_noise.png")

def sift_key_by_basis(alice_bits, alice_bases, bob_bases, bob_results):
    
    alice_z, bob_z = [], []  # Computational basis (0)
    alice_x, bob_x = [], []  # Hadamard basis (1)

    for i in range(len(alice_bits)):
        if alice_bases[i] == bob_bases[i]:
            if alice_bases[i] == 0:
                alice_z.append(int(alice_bits[i]))
                bob_z.append(int(bob_results[i]))
            else:
                alice_x.append(int(alice_bits[i]))
                bob_x.append(int(bob_results[i]))

    return alice_z, bob_z, alice_x, bob_x

def plot_qber_asymmetry_amplitude_damping(
    gamma_probs, n, trials, prepare_qubits, transmit_damping, 
    generate_bases, measure_qubits, calculate_qber
):
    qber_z_values = []
    qber_x_values = []

    for gamma in gamma_probs:
        print(f"Running Amplitude Damping simulation for gamma = {gamma:.2f}")
        qber_z_list = []
        qber_x_list = []

        for _ in range(trials):
            # Alice
            alice_bits, alice_bases, alice_circuits = prepare_qubits(n)

            # Amplitude Damping Channel
            received_circuits = transmit_damping(alice_circuits, gamma=gamma)

            # Bob
            bob_bases = generate_bases(n)
            bob_results = measure_qubits(received_circuits, bob_bases)

            # Sift and separate by basis
            alice_z, bob_z, alice_x, bob_x = sift_key_by_basis(
                alice_bits, alice_bases, bob_bases, bob_results
            )

            # Calculate independent QBERs
            qber_z = calculate_qber(alice_z, bob_z)
            qber_x = calculate_qber(alice_x, bob_x)
            
            qber_z_list.append(qber_z)
            qber_x_list.append(qber_x)

        # Average across trials
        qber_z_values.append(np.mean(qber_z_list))
        qber_x_values.append(np.mean(qber_x_list))

    
    plt.figure(figsize=(8, 5))
    plt.plot(gamma_probs, qber_z_values, marker='o', color='blue', label='$QBER_Z$ (Computational Basis)')
    plt.plot(gamma_probs, qber_x_values, marker='s', color='orange', label='$QBER_X$ (Hadamard Basis)')

    plt.xlabel("Amplitude Damping Probability ($\gamma$)")
    plt.ylabel("Quantum Bit Error Rate (QBER)")
    plt.title("Basis-Dependent Error Asymmetry under Amplitude Damping")
    plt.grid(True)
    plt.legend()

    plt.savefig("qber_asymmetry_damping.png")
    plt.close('all')
    print("\nGraph saved as qber_asymmetry_damping.png")