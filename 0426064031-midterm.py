# EEE 6516 midterm assignment: skeleton (replace every TODO).
# Copyright (c) 2026 Sajid Muhaimin Choudhury. All rights reserved.

"""Your midterm simulation study. Run with:  python assignment_skeleton.py

Keep eee6516_helpers.py in the same folder. One command must regenerate
every number and figure in your report. Use textbook qubit order
(qubit 0 leftmost) for every bit string you report.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # write figures to files
import matplotlib.pyplot as plt              # noqa: E402
from qiskit import QuantumCircuit            # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402,F401
from qiskit.visualization import plot_histogram

import eee6516_helpers as hp                 # noqa: E402
import itertools

# ---- 1. Personal parameters (copy exactly from the issued table) ----
STUDENT_ID = "0426064031"
FAMILY = "S"                                      # T, S, C or B
PARAMS = {"alpha": np.pi/10, "message": "11"}     # TODO: e.g. {"theta": ..., "phi": ...}
SHOTS = 4000                                      # TODO: issued N
SHOTS_LST = [100, 1000, 10000]
SEED = 30446                                      # TODO: issued seed
SEED_GEN = itertools.count(SEED)
P_ERR = 0.02                                      # TODO: issued error rate p
P_ERRS = [0, P_ERR/2, P_ERR, 2*P_ERR]
ALPHAS = [0, PARAMS["alpha"], np.pi/4, np.pi/2 - PARAMS["alpha"], np.pi/2]
ALPHA_LBLS = ["0", "pi/10", "pi/4", "2pi/5", "pi/2"]
MESSAGES = ["00", "01", "10", "11"]

def predictions(alpha=PARAMS["alpha"], message=PARAMS["message"], simulation=False, c_print=False):
       
    if simulation:
        success_prob = ((np.cos(alpha) + np.sin(alpha)) / np.sqrt(2)) ** 2
        flipped = str(1 - int(message[0])) + message[1]     # if first bit flipped
        
        probs = {msg: 0.0 for msg in MESSAGES}                  # every other string: 0
        
        probs[message] = float(success_prob)
        probs[flipped] = float(1 - success_prob)
        return probs
    else:
        results = {
            '00': {'00': 0.7938926261462362, '01': 0.0, '10': 0.20610737385376376, '11': 0.0},
            '01': {'00': 0.0, '01': 0.7938926261462362, '10': 0.0, '11': 0.20610737385376376},
            '10': {'00': 0.20610737385376376, '01': 0.0, '10': 0.7938926261462362, '11': 0.0},
            '11': {'00': 0.0, '01': 0.20610737385376376, '10': 0.0, '11': 0.7938926261462362},
        }

        if c_print:
            outcomes = ['00', '01', '10', '11']
    
            print("| Sent Message | " + "| ".join(f"P('{o}')" for o in outcomes) + " |")

            for msg, probs in results.items():
                row = " | ".join(f"{probs.get(o, 0.0):.4f}" for o in outcomes)
                print(f"| **`'{msg}'`** | {row} |")
        else:
            if message == "00":
                return results["00"]
            if message == "01":
                return results["01"]
            if message == "10":
                return results["10"]
            if message == "11":
                return results["11"]
                
            
def build_circuit(alpha=PARAMS["alpha"], message=PARAMS["message"], measure=True):
    # classical bits
    b0, b1 = int(message[0]), int(message[1])

    # quantum bits
    qc = QuantumCircuit(2, 2)

    # creating the shared state
    qc.ry(2 * alpha, 0)        # qubit_0: cos(alpha)|0> + sin(alpha)|1>
    qc.cx(0, 1)                # |R_alpha> = cos(alpha)|00> + sin(alpha)|11>
    qc.barrier()

    # encoding the two classical bits on qubit_0
    if b1:
        qc.x(0)
    if b0:
        qc.z(0)
    qc.barrier()

    # decoding
    qc.cx(0, 1)
    qc.h(0)

    # measuring
    if measure:
        qc.measure([0, 1], [0, 1])

    fig = qc.draw("mpl", filename="task2_superdensecoding_circuit.png")
    plt.close(fig)
    return qc
    
def exact_check():
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("Task 2: Statevector Check in Textbook Order", fontsize=16, y=1.03)
    # Create a 2x2 outer grid of subfigures (one per message)
    subfigs = fig.subfigures(2, 2).flatten()
    
    for idx, m in enumerate(MESSAGES):
        qc = build_circuit(message=m, measure=False)
        sv = Statevector(qc).reverse_qargs()       # keys now read q0 q1
        #print(hp.exact_probabilities(qc, p=0.0))
        probs = sv.probabilities_dict()
        #exact = {s: float(probs.get(s, 0.0)) for s in MESSAGES}
            
        sv_r = Statevector(build_circuit(message=m, measure=False))
        probs_r = sv_r.probabilities_dict()  
        #r_order = {s: float(probs_r.get(s, 0.0)) for s in MESSAGES}
    
        pred = predictions(alpha=PARAMS["alpha"], message=m)
        
        subfig = subfigs[idx]
        subfig.suptitle(f"Message: {m}", fontsize=13, fontweight="bold")
    
        # Create 1x2 inner subplots inside this subfigure
        inner_axes = subfig.subplots(1, 2, sharey=True)
    
        # Left inner plot: Textbook order
        plot_histogram(probs, ax=inner_axes[0])
        inner_axes[0].set_title("Textbook Order (q0 q1)")
        inner_axes[0].grid(True)
        inner_axes[0].set_ylim(0, 1.0)
    
        # Right inner plot: Qiskit order
        plot_histogram(probs_r, ax=inner_axes[1])
        inner_axes[1].set_title("Qiskit Order (q1 q0)")
        inner_axes[1].grid(True)
        inner_axes[0].set_ylim(0, 1.0)
    
    fig.savefig("task2_statevector_check_in_textbook_order.png")
    plt.close(fig)



def sampled_run():
    print("\n--- Task 3: All Four Messages at alpha = pi/10 ---")
    for m in MESSAGES:
        seed = next(SEED_GEN)
        
        qc = build_circuit(alpha=PARAMS["alpha"], message=m, measure=True)
        
        counts = hp.run_counts(qc, shots=SHOTS, seed=seed, p=0.0)
        
        freqs = hp.probabilities(counts)
        
        pred = predictions(alpha=PARAMS["alpha"], message=m, simulation=False)
        print(f"Sent {m} (shots={SHOTS}, seed={seed}):")
        
        for msg in MESSAGES:
            p_hat = freqs.get(msg, 0.0)
            p_true = pred[msg]
            se = hp.se_probability(p_true, SHOTS)
            z = hp.z_score(p_hat, p_true, se)
            if se > 0:
                status = f"SE={se:.4f}, z={z:+.2f}"
            else:
                status = f"SE=0.0000 (exact boundary; observed {counts.get(msg, 0)} counts)"
            print(f"{msg}: count={counts.get(msg, 0):4d}, P_hat={p_hat:.4f}, P_pred={p_true:.4f} ({status})")

    print(f"\n--- Task 3: Simulation with Different Alpha for Message {PARAMS['message']} ---")
    m_target = PARAMS["message"]
    sampled_succ = []
    sampled_ses = []

    for alpha, alpha_lbl in zip(ALPHAS, ALPHA_LBLS):
        seed = next(SEED_GEN)
        qc = build_circuit(alpha=alpha, message=m_target, measure=True)
        
        counts = hp.run_counts(qc, shots=SHOTS, seed=seed, p=0.0)
        freqs = hp.probabilities(counts)
        pred = predictions(alpha=alpha, message=m_target, simulation=True)
        
        p_hat = freqs.get(m_target, 0.0)
        p_true = pred[m_target]
        se = hp.se_probability(p_true, SHOTS)
        z = hp.z_score(p_hat, p_true, se)

        sampled_succ.append(p_hat)
        sampled_ses.append(se)

        dist_str = "  ".join(f"P_hat({msg})={freqs.get(msg, 0.0):.4f}" for msg in MESSAGES)
        print(f"alpha={alpha_lbl:5s}, seed={seed}): {dist_str} | "
              f"P_succ_hat={p_hat:.4f}, P_pred={p_true:.4f}, SE={se:.4f}, z={z:+.2f}")

    # Plot success probability vs alpha with error bars and predicted curve
    a_grid = np.linspace(0, np.pi / 2, 200)
    p_curve = ((np.cos(a_grid) + np.sin(a_grid)) / np.sqrt(2)) ** 2

    plt.figure(figsize=(16, 9))
    plt.plot(a_grid, p_curve, "k-", label=r"Predicted $P_{\mathrm{succ}}(\alpha) = \frac{1+\sin(2\alpha)}{2}$")
    plt.errorbar(ALPHAS, sampled_succ, yerr=sampled_ses, fmt="o", capsize=4, label=f"Sampled ($N={SHOTS}$)")
    plt.xticks(ALPHAS, [r"$0$", r"$\frac{\pi}{10}$", r"$\frac{\pi}{4}$", r"$\frac{2\pi}{5}$", r"$\frac{\pi}{2}$"])
    plt.xlabel(r"Entanglement angle $\alpha$ (rad)")
    plt.ylabel(f"Success probability $P({m_target})$")
    plt.title(f"Superdense Coding Success Probability vs. $\\alpha$ (message={m_target})")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("task3_alpha_simulation.png")
    plt.close()
    print("Saved task3_alpha_simulation.png")

def error_against_shots():
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharey=True, layout="constrained")
    axes = axes.flatten()

    for idx, msg in enumerate(MESSAGES):
        print(f"\n--- Message: {msg} ---")
        p_true = predictions(alpha=PARAMS["alpha"], message=msg, simulation=False)[msg]
        abs_errors = []
        theo_ses = []

        for shots in SHOTS_LST:
            seed = next(SEED_GEN)
            qc = build_circuit(alpha=PARAMS["alpha"], message=msg, measure=True)
            counts = hp.run_counts(qc, shots=shots, seed=seed, p=0.0)
            p_hat = hp.probabilities(counts).get(msg, 0.0)
            err = abs(p_hat - p_true)
            se = hp.se_probability(p_true, shots)
            abs_errors.append(err)
            theo_ses.append(se)
            print(f"  N = {shots:5d}, seed={seed}: P_hat={p_hat:.4f}, |P_hat - P|={err:.4f}, SE={se:.4f}")

        ax = axes[idx]
        ax.loglog(SHOTS_LST, abs_errors, "o-", label=r"Sampled error $|\hat{P} - P|$")
        ax.loglog(SHOTS_LST, theo_ses, "s--", label=r"Standard error $\sqrt{P(1-P)/N}$")
        ax.set_xlabel("Number of shots $N$")
        ax.set_ylabel("Probability error")
        ax.set_title(f"Message = {msg} ($P={p_true:.4f}$)")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.legend()

    fig.suptitle(r"Sampling Error vs. Shots ($\alpha=\pi/10$)", fontsize=16, fontweight="bold")
    fig.savefig("task3_error_vs_shots.png")
    plt.close(fig)
    print("\nSaved task3_error_vs_shots.png")

def noise_study():
    msg = PARAMS["message"]
    
    qc_nom = build_circuit(alpha=PARAMS["alpha"], message=PARAMS["message"], measure=False)
    qc_meas = build_circuit(alpha=PARAMS["alpha"], message=PARAMS["message"], measure=True)
    
    exact_fom = []
    sampled_fom = []
    sampled_ses = []

    for p_err in P_ERRS:
        seed = next(SEED_GEN)
        
        exact_probs = hp.exact_probabilities(qc_nom, p=p_err)
        p_exact = exact_probs.get(msg, 0.0)

        counts = hp.run_counts(qc_meas, shots=SHOTS, seed=seed, p=p_err)
        p_hat = hp.probabilities(counts).get(msg, 0.0)
        se = hp.se_probability(p_exact, SHOTS)

        exact_fom.append(p_exact)
        sampled_fom.append(p_hat)
        sampled_ses.append(se)
        print(f"  p={p_err:.4f} (seed={seed}): exact P({msg})={p_exact:.4f}, sampled P_hat({msg})={p_hat:.4f} +/- {se:.4f}")

    plt.figure(figsize=(16, 9))
    plt.plot(P_ERRS, exact_fom, "k-", label="Exact noisy probability")
    plt.errorbar(P_ERRS, sampled_fom, yerr=sampled_ses, fmt="o", capsize=4, label=f"Sampled ($N={SHOTS}$)")
    plt.axhline(0.25, color="gray", linestyle=":", label="Random guess floor (0.25)")
    plt.xlabel("Depolarising error rate $p$")
    plt.ylabel(f"Success probability $P({msg})$")
    plt.title(f"Degradation Under Depolarising Noise (message={msg})")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("task4_noise_study.png")
    plt.close()
    print("Saved task4_noise_study.png")


def main():
    print("Simulation Environment Information:")
    hp.print_environment(seed=SEED)
    
    print("\nStudent Information:")
    print(f"Student ID: {STUDENT_ID}, Problem Family: {FAMILY}, Parameters Specification: {PARAMS}")
    print("\n")

    print("--- Task 1: Hand predictions, typed in as numbers as well for Simulation with Multiple Parameters ---")
    predictions(alpha=PARAMS["alpha"], message=PARAMS["message"], simulation=False, c_print=True)
    print("\n")
    
    print("--- Task 2: Building the Quantum Circuit for Superdense Coding ---")
    build_circuit(alpha=PARAMS["alpha"], message=PARAMS["message"], measure=True)
    print("\n")

    print("--- Task 2: Statevector check in textbook order ---")
    exact_check()
    print("\n")

    print("--- Task 3: Run with SHOTS and SEED; Estimates and SEs ---")
    sampled_run()

    print("\n--- Task 3: Error vs Shots N (N = 100, 1000, 10000) ---")
    error_against_shots()

    print("\n--- Task 4: Noise Study (rates 0, P_ERR/2, P_ERR, 2*P_ERR) ---")
    noise_study()

if __name__ == "__main__":
    main()