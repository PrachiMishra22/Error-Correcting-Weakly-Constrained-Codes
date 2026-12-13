#This code implements Algorithm 1
import math
import os
import statistics
from concurrent.futures import ProcessPoolExecutor

from SamplingEuleriancycle_G7 import (P, generate_initial_state)
from Adjacentloop_G7 import (run_mh, energy)


# ============================================================
# MODULE 3 PARAMETERS
# ============================================================

n = 20
d = 7
t = 100
tau = 1000000
delta = 0.001
num_runs = 10

# Actual value of N = |C_wcc|
N = 2520

root = "A"


# ============================================================
# PARALLEL WORKER FUNCTION (RUNS 1 SAMPLE ON 1 CPU CORE)
# ============================================================

def _single_sample_worker(args):
    P_mat, n_val, d_val, beta_val, tau_val, root_val = args

    # Generate a fresh X0 and its corresponding edge_copies
    X0, edge_copies = generate_initial_state(P_mat, n_val, root=root_val)
    x0_state1 = X0["cycle1"]
    x0_state2 = X0["cycle2"]

    # Run Module 2 (tau MH steps)
    sample_state1, sample_state2 = run_mh(
        initial_state1=x0_state1,
        initial_state2=x0_state2,
        edge_copies=edge_copies,
        beta=beta_val,
        d=d_val,
        tau=tau_val,
        root=root_val
    )

    # Compute energy E and weight X_j = exp(-E / (n - d))
    E = energy(sample_state1["labels"], sample_state2["labels"], d_val)
    X = math.exp(-E / (n_val - d_val))

    return E, X


# ============================================================
# MODULE 3: SINGLE RUN ESTIMATOR (PARALLELIZED OVER t SAMPLES)
# ============================================================

def estimate_Z_fresh_X0(P, n, d, t, tau, delta, N, executor, root="A", run_id=1):

    beta = 0.0
    Z0 = N ** 2
    Z = Z0
    iteration = 0
    delta_beta = 1.0 / (n - d)

    while True:
        iteration += 1

        # Prepare arguments for all t independent samples at current beta
        worker_args = [(P, n, d, beta, tau, root) for _ in range(t)]

        # Execute all t samples in parallel across available CPU cores
        results = list(executor.map(_single_sample_worker, worker_args))

        # Collect energies and sum_X in order
        sampled_energies = [res[0] for res in results]
        sum_X = sum(res[1] for res in results)

        # Compute Y_i and update Z
        Y = sum_X / t
        Z = Z * Y
        difference = 1.0 - Y

        # Optional lightweight progress indicator per beta step
        print(f"[Run {run_id:2d} | Iter {iteration:2d}] beta = {beta:.6f} | "
              f"Y_i = {Y:.6f} | 1 - Y_i = {difference:.6f} | Z = {Z:.2f}")

        # ====================================================
        # FIRST-HIT CONVERGENCE CHECK
        # ====================================================
        if iteration > 1 and difference <= delta:
            beta_star = beta + delta_beta
            Z_hat = Z
            C_EC_hat = (N ** 2) / Z_hat
            R_MCMC = (1.0 / n) * math.log2((N ** 2) / Z_hat)

            print("\n" + "-" * 60)
            print(f"RUN {run_id} CONVERGED AT ITERATION {iteration} (beta = {beta:.6f})")
            print("-" * 60)
            print(f"Final iteration sampled energies (t={t}):")
            print(sampled_energies)
            print(f"Final Y_i      : {Y:.6f} (1 - Y_i = {difference:.6f})")
            print(f"Final beta*    : {beta_star:.6f}")
            print(f"Final Z_beta*  : {Z_hat:.4f}")
            print(f"Estimated |C|  : {C_EC_hat:.4f}")
            print(f"Estimated Rate : {R_MCMC:.6f}")
            print("-" * 60 + "\n")

            return {
                "run": run_id,
                "iterations": iteration,
                "beta_star": beta_star,
                "Z_hat": Z_hat,
                "C_EC_hat": C_EC_hat,
                "R_MCMC": R_MCMC,
                "final_energies": sampled_energies
            }

        # Increase inverse temperature for next step
        beta += delta_beta


# ============================================================
# MAIN BLOCK: RUN 10 INDEPENDENT TRIALS & TABULATE
# ============================================================

if __name__ == "__main__":

    num_cores = os.cpu_count()
    print("=" * 75)
    print(f"STARTING {num_runs} INDEPENDENT MCMC RUNS (PARALLELIZED ON {num_cores} CPU CORES)")
    print(f"Parameters: n={n}, d={d}, t={t}, tau={tau}, delta={delta}, N={N}")
    print("=" * 75 + "\n")

    all_results = []

    # Reuse a single ProcessPoolExecutor across all 10 runs for maximum speed
    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        for run_idx in range(1, num_runs + 1):
            print("=" * 75)
            print(f"STARTING RUN {run_idx} OF {num_runs}")
            print("=" * 75)

            res = estimate_Z_fresh_X0(
                P=P, n=n, d=d, t=t, tau=tau,
                delta=delta, N=N, executor=executor,
                root=root, run_id=run_idx
            )
            all_results.append(res)

    # ========================================================
    # TABULATE RESULTS ACROSS ALL 10 RUNS
    # ========================================================

    print("\n" + "=" * 75)
    print(f"SUMMARY TABLE ACROSS {num_runs} RUNS (d={d}, t={t}, tau={tau})")
    print("=" * 75)
    print(f"{'Run':>4} | {'Iters':>5} | {'beta*':>10} | {'Z_beta*':>14} | {'|C_EC|':>10} | {'R_MCMC':>12}")
    print("-" * 75)

    for r in all_results:
        print(f"{r['run']:>4d} | {r['iterations']:>5d} | {r['beta_star']:>10.6f} | "
              f"{r['Z_hat']:>14.2f} | {r['C_EC_hat']:>10.2f} | {r['R_MCMC']:>12.6f}")

    print("-" * 75)

    # Compute Summary Statistics (Mean & Std Dev)
    betas = [r["beta_star"] for r in all_results]
    Zs = [r["Z_hat"] for r in all_results]
    Cs = [r["C_EC_hat"] for r in all_results]
    Rs = [r["R_MCMC"] for r in all_results]

    print(f"{'Mean':>4} | {'-':>5} | {statistics.mean(betas):>10.6f} | "
          f"{statistics.mean(Zs):>14.2f} | {statistics.mean(Cs):>10.2f} | {statistics.mean(Rs):>12.6f}")

    if len(all_results) > 1:
        print(f"{'Std':>4} | {'-':>5} | {statistics.stdev(betas):>10.6f} | "
              f"{statistics.stdev(Zs):>14.2f} | {statistics.stdev(Cs):>10.2f} | {statistics.stdev(Rs):>12.6f}")

    print("=" * 75)
    # To run the code: python3 Parallel_estimator.py > outputd7.txt 2>&1