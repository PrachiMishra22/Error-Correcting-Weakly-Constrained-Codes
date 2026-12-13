#This code compute the optimal weak constraint for the no-11 constrained system  for edge (x11-->110)
# and subsequently maxentropic MC and n-integral chain 
#We choose n_min=20, i.e. we find 20-integral Maarkov chain

import argparse
import sys

import numpy as np
from scipy.linalg import eig
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    brentq,
    milp,
    minimize,
    minimize_scalar,
)


# ============================================================
# 1. DEFINE THE (3,2)-SWCC GRAPH G
# ============================================================

N_MIN = 20  #20-integral stationary MC.
DISTANCES = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
ZERO_RATE_DELTA = 4 / 9

vertices = ["x11", "110", "101"]
idx = {v: i for i, v in enumerate(vertices)}

# (source, destination, edge name, label)
edges = [
    ("x11", "x11", "e1", 1),
    ("x11", "110", "e2", 0),  # Weakly constrained edge
    ("110", "101", "e3", 1),
    ("101", "x11", "e4", 1),
]
EDGE_NAMES = [name for _, _, name, _ in edges]


# ============================================================
# 2. MARCUS-ROTH DUAL FORMULA (OUTER OPTIMIZATION FOR p*)
# ============================================================

def spectral_radius(matrix):
    """Return the Perron root of a nonnegative matrix."""
    return float(np.linalg.eigvals(matrix).real.max())


def log_lambda_f(x):
    return np.log2(spectral_radius(A_matrix([2.0 ** (-x)])))


def product_matrix(x, z):
    """Weighted adjacency matrix of the product graph.

    A = x11, B = 110, C = 101. Rows and columns follow the order below.
    """
    u = np.exp2(-x)  # Weight for each use of e2
    v = np.exp2(-z)  # Weight for a Hamming mismatch
    w = u * v

    return np.array([
        # AA  AB  AC  BA   BB   BC  CA  CB  CC
        [  1,  w,  0,  w,  u*u,  0,  0,  0,  0],  # AA
        [  0,  0,  1,  0,    0,  w,  0,  0,  0],  # AB
        [  1,  0,  0,  w,    0,  0,  0,  0,  0],  # AC
        [  0,  0,  0,  0,    0,  0,  1,  w,  0],  # BA
        [  0,  0,  0,  0,    0,  0,  0,  0,  1],  # BB
        [  0,  0,  0,  0,    0,  0,  1,  0,  0],  # BC
        [  1,  w,  0,  0,    0,  0,  0,  0,  0],  # CA
        [  0,  0,  1,  0,    0,  0,  0,  0,  0],  # CB
        [  1,  0,  0,  0,    0,  0,  0,  0,  0],  # CC
    ], dtype=float)


def log_lambda_g(x, z):
    return np.log2(spectral_radius(product_matrix(x, z)))


def inner_dual_F(p):
    """Minimize the single-graph dual for a fixed edge frequency p."""
    result = minimize_scalar(
        lambda x: p * x + log_lambda_f(x),
        method="brent",
        options={"xtol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"F minimization failed: {result.message}")
    return float(result.fun), float(result.x)


def inner_dual_G(p, delta, x_init=0.0):
    """Minimize the product-graph dual using its analytic gradient."""

    def objective(theta):
        x, z = theta
        matrix = product_matrix(x, z)
        vals, left, right = eig(matrix, left=True, right=True)
        k = vals.real.argmax()
        lam = vals[k].real
        a, b = left[:, k].real, right[:, k].real
        mass = a[:, None] * matrix * b[None, :] / (lam * (a @ b))

        # A mismatch uses e2 exactly once. AA -> BB uses it twice.
        mismatch = (
            mass[0, 1] + mass[0, 3] + mass[1, 5]
            + mass[2, 3] + mass[3, 7] + mass[6, 1]
        )
        zero_count = mismatch + 2 * mass[0, 4]
        value = 2 * p * x + delta * z + np.log2(lam)
        return value, np.array([2 * p - zero_count, delta - mismatch])

    result = minimize(
        objective, [x_init, 1.0], jac=True, method="L-BFGS-B",
        bounds=[(-60.0, 60.0), (0.0, 60.0)],
        options={"ftol": 1e-14, "gtol": 1e-10, "maxls": 80},
    )
    if not result.success:
        raise RuntimeError(f"Product dual failed for p={p}: {result.message}")
    return float(result.fun), float(result.x[0]), float(result.x[1])


def outer_objective(p, delta):
    """Evaluate 2 F(p) - G(p, delta) and return the associated dual data."""
    f_val, x_f = inner_dual_F(p)
    if delta == 0:
        # Identical outputs have pair entropy F.
        g_val, x_g, z_g = f_val, x_f / 2, np.inf
    elif delta >= 2 * p * (1 - p):
        # The distance constraint is inactive for independent walks.
        g_val, x_g, z_g = 2 * f_val, x_f, 0.0
    else:
        g_val, x_g, z_g = inner_dual_G(p, delta, x_f)
    return 2 * f_val - g_val, f_val, g_val, x_f, x_g, z_g


def solve_mr_optimal_p(delta, n_grid=80):
    """Maximize the MR rate over p by refining peaks of a grid search."""
    if not 0 <= delta < ZERO_RATE_DELTA:
        raise ValueError("Use 0 <= delta < 4/9 for the positive-rate search.")
    if n_grid < 5:
        raise ValueError("Use at least five grid points.")

    if delta == 0:
        lam = spectral_radius(A_matrix([1.0]))
        p_opt = (lam - 1) / (3 * lam - 2)
    else:
        lower = delta / (1 + np.sqrt(1 - 2 * delta))
        grid = np.linspace(lower, 1 / 3, n_grid)
        # Both endpoints have zero rate. Optimize only interior types.
        rates = np.zeros(n_grid)
        for i in range(1, n_grid - 1):
            rates[i] = outer_objective(grid[i], delta)[0]

        best = int(np.argmax(rates[1:-1])) + 1
        p_opt = grid[best]
        for i in range(1, n_grid - 1):
            if rates[i] > 0 and rates[i] >= max(rates[i - 1], rates[i + 1]):
                result = minimize_scalar(
                    lambda p: -outer_objective(p, delta)[0],
                    bounds=(grid[i - 1], grid[i + 1]),
                    method="bounded",
                    options={"xatol": 1e-10},
                )
                if result.success and -result.fun > rates[best]:
                    p_opt, rates[best] = result.x, -result.fun

    rate, f, g, xf, xg, zg = outer_objective(p_opt, delta)
    return {
        "delta": delta,
        "rate": max(0.0, rate),
        "p_opt": p_opt,
        "F_opt": f,
        "G_opt": g,
        "x_F": xf,
        "x_G": xg,
        "z_G": zg,
        "kkt_gap": abs(xf - xg),
    }


def mr_rate(delta, grid_size=81):
    """Return (p_star, MR rate), with (0, 0) for the zero-rate region."""
    if ZERO_RATE_DELTA <= delta <= 1:
        return 0.0, 0.0
    result = solve_mr_optimal_p(delta, grid_size)
    return result["p_opt"], result["rate"]


# ============================================================
# 3. WEIGHTED ADJACENCY MATRIX A(z) AND PERRON DATA
# ============================================================

def A_matrix(z):
    """Weight the edge x11 -> 110 by z[0]."""
    return np.array([
        [1.0, z[0], 0.0],
        [0.0,  0.0, 1.0],
        [1.0,  0.0, 0.0],
    ])


def perron_data(z):
    vals, left, right = eig(A_matrix(z), left=True, right=True)
    k = vals.real.argmax()
    x, y = right[:, k].real, left[:, k].real
    # Choose the positive right vector and normalize y^T x to one.
    x = x * np.sign(x.sum())
    return float(vals[k].real), x, y / (y @ x)


def edge_probabilities(z):
    """Compute stationary edge masses from the left and right Perron vectors."""
    lam, x, y = perron_data(z)
    matrix = A_matrix(z)
    probabilities = {
        name: matrix[idx[u], idx[v]] * y[idx[u]] * x[idx[v]] / lam
        for u, v, name, _ in edges
    }
    return probabilities, lam, x, y


# ============================================================
# 4. FIND THE MAXENTROPIC MARKOV CHAIN VIA A ROOT SOLVER
# ============================================================

def solve_maxentropic_mc(target_p):
    """Find the maximum-entropy chain with P(e2) = target_p."""
    if not 0 < target_p < 1 / 3:
        raise ValueError("A full-support chain requires 0 < p < 1/3.")

    def residual(x):
        probabilities, *_ = edge_probabilities([np.exp2(-x)])
        return probabilities["e2"] - target_p

    _, xf = inner_dual_F(target_p)
    tilt = brentq(residual, xf - 2, xf + 2)
    z_star = np.array([np.exp2(-tilt)])
    P_star, lam, *_ = edge_probabilities(z_star)
    return P_star, z_star, lam


# ============================================================
# 5. MILP FOR THE CLOSEST n_min-INTEGRAL STATIONARY CHAIN
# ============================================================

def solve_n_integral_milp(P_star, *, require_full_support=True):
    """Minimize the L1 distance from the target counts at N_MIN."""
    m = len(edges)
    n_min = int(N_MIN)
    minimum = int(require_full_support)
    if n_min != N_MIN or n_min < 1:
        raise ValueError("n_min must be a positive integer.")
    if require_full_support and n_min < m:
        raise ValueError(f"Full support requires n_min >= {m}.")

    # Variables are the m integer counts followed by m absolute deviations.
    desired_counts = n_min * np.array([P_star[name] for name in EDGE_NAMES])
    objective = np.r_[np.zeros(m), np.ones(m)]
    integrality = np.r_[np.ones(m), np.zeros(m)]
    lower_bounds = np.r_[np.full(m, minimum), np.zeros(m)]

    # The counts sum to n_min and balance at every vertex.
    flow = np.zeros((len(vertices), m))
    for j, (u, v, _, _) in enumerate(edges):
        flow[idx[u], j] += 1
        flow[idx[v], j] -= 1

    totals = np.vstack([np.ones(m), flow])
    A_eq = np.hstack([totals, np.zeros_like(totals)])
    b_eq = np.r_[n_min, np.zeros(len(vertices))]

    # Enforce d_e >= |N_e - n_min P_hat(e)|.
    eye = np.eye(m)
    A_ub = np.block([[eye, -eye], [-eye, -eye]])
    b_ub = np.r_[desired_counts, -desired_counts]

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower_bounds, np.inf),
        constraints=[
            LinearConstraint(A_eq, b_eq, b_eq),
            LinearConstraint(A_ub, -np.inf, b_ub),
        ],
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(f"MILP failed: {result.message}")

    counts = np.rint(result.x[:m]).astype(int)
    if counts.sum() != n_min or np.any(flow @ counts) or np.any(counts < minimum):
        raise RuntimeError("Invalid stationary edge counts.")

    P = dict(zip(EDGE_NAMES, counts / n_min))
    return counts, P, desired_counts


# ============================================================
# 6. ENTROPY RATE AND EDGE DISTRIBUTIONS
# ============================================================

def entropy_rate(P):
    """Return the entropy rate in bits per symbol and the vertex distribution."""
    pi = {v: sum(P[name] for u, _, name, _ in edges if u == v) for v in vertices}
    entropy = -sum(
        P[name] * np.log2(P[name] / pi[u]) for u, _, name, _ in edges if P[name] > 0
    )
    return entropy, pi


def joint_matrix(P):
    """Build the joint edge probability matrix in state order x11, 110, 101."""
    return np.array([
        [P["e1"], P["e2"], 0.0],
        [0.0, 0.0, P["e3"]],
        [P["e4"], 0.0, 0.0],
    ], dtype=float)


def transition_matrix(P):
    """Conditional transition matrix for the full-support target chain."""
    joint = joint_matrix(P)
    return joint / joint.sum(axis=1, keepdims=True)


def chains_from_p_star(p_star, *, require_full_support=True):
    """Compute the target chain and the fixed n_min-integral chain."""
    p_star = float(p_star)
    P_hat, z_star, lam = solve_maxentropic_mc(p_star)
    counts, P, desired = solve_n_integral_milp(
        P_hat, require_full_support=require_full_support
    )

    # Stationarity forces P(e2) = P(e3) = P(e4).
    target = [1 - 3 * p_star, p_star, p_star, p_star]
    if not np.allclose([P_hat[e] for e in EDGE_NAMES], target, rtol=0, atol=1e-9):
        raise RuntimeError("The computed chain does not match the target frequencies.")

    return {
        "P_hat": P_hat,
        "T_hat": transition_matrix(P_hat),
        "z_star": float(z_star[0]),
        "lambda_star": lam,
        "counts": dict(zip(EDGE_NAMES, map(int, counts))),
        "desired_counts": desired,
        "P_n": P,
        "P_n_matrix": joint_matrix(P),
    }


# ============================================================
# 7. MAIN DRIVER
# ============================================================

def print_mr_table(*, distances=DISTANCES, require_full_support=True):
    """Summarize all distances. The MR rate is evaluated at p*."""
    print(f"(3,2)-SWCC   n_min = {N_MIN}")
    print(
        f"{'delta':>6}  {'p*':>11}  {'MR rate':>10}  "
        f"{'n_min p':>7}  {'p':>10}  {'1 - 3p':>10}"
    )

    for distance in distances:
        delta = float(distance)
        label = f"{delta:.2f}" if delta == round(delta, 2) else str(delta)
        p_star, rate = mr_rate(delta)
        if delta >= ZERO_RATE_DELTA:
            print(
                f"{label:>6}  {'any [0,1/3]':>11}  {rate:10.8f}  "
                f"{'-':>7}  {'-':>10}  {'-':>10}"
            )
            continue

        chain = chains_from_p_star(p_star, require_full_support=require_full_support)
        k = chain["counts"]["e2"]
        P = chain["P_n"]
        print(
            f"{label:>6}  {p_star:11.8f}  {rate:10.8f}  "
            f"{k:7d}  {P['e2']:10.8f}  {P['e1']:10.8f}"
        )


def print_heading(title):
    print(f"\n{title}\n{'=' * len(title)}")


def run_example(delta, *, details=False, require_full_support=True):
    """Display one distance. Assign the return value to reuse the results."""
    delta = float(delta)
    if not 0 <= delta <= 1:
        raise ValueError("Relative distance delta must lie in [0, 1].")

    # Step A. MR dual optimization for p* = P_hat(e2).
    print_heading(f"MR RATE AND OPTIMAL WEAK CONSTRAINT (delta = {delta:g})")
    if delta >= ZERO_RATE_DELTA:
        print("The MR rate is zero for every p in [0, 1/3]. No chain is selected.")
        return {"mr": {"delta": delta, "p_opt": None, "rate": 0.0}}

    mr = solve_mr_optimal_p(delta)
    print(f"MR rate            = {mr['rate']:.8f} bits/symbol")
    print(f"Optimal p*         = {mr['p_opt']:.8f}  (e2, x11 -> 110)")
    if details:
        print(f"F = {mr['F_opt']:.8f}    G = {mr['G_opt']:.8f}")
        print(
            f"x_F = {mr['x_F']:.8f}    x_G = {mr['x_G']:.8f}    "
            f"z_G = {mr['z_G']:.8f}    |x_F - x_G| = {mr['kkt_gap']:.2e}"
        )

    # Step B. Maximum-entropy chain at the target frequency.
    chain = chains_from_p_star(mr["p_opt"], require_full_support=require_full_support)
    P_hat = chain["P_hat"]
    H_hat, pi_hat = entropy_rate(P_hat)

    print_heading("MAXENTROPIC MARKOV CHAIN (PERRON-FROBENIUS)")
    for name in EDGE_NAMES:
        print(f"P_hat({name})          = {P_hat[name]:.8f}")
    if details:
        print(f"z1 = {chain['z_star']:.10f}    2^(-x_F) = {2 ** (-mr['x_F']):.10f}")
        print(f"Sum P_hat(e)       = {sum(P_hat.values()):.10f}")
        for v in vertices:
            print(f"pi_hat({v})        = {pi_hat[v]:.10f}")

    # Step C. The fixed n_min-integral chain from the MILP.
    P, counts = chain["P_n"], chain["counts"]
    H, _ = entropy_rate(P)
    print_heading(f"CLOSEST {N_MIN}-INTEGRAL STATIONARY CHAIN (MILP)")
    print(f"p = P(e2)          = {P['e2']:.8f}")
    print(f"1 - 3p = P(e1)     = {P['e1']:.8f}")
    print(f"Counts at n_min={N_MIN} = {tuple(counts.values())}")

    if details:
        print(f"\n{'Edge':<6} {'n_min P_hat(e)':>15} {'N(e)':>6} {'P(e)':>12}")
        for name, target in zip(EDGE_NAMES, chain["desired_counts"]):
            print(f"{name:<6} {target:15.6f} {counts[name]:6d} {P[name]:12.8f}")
        print(f"Total edges = {sum(counts.values())}")

        print("\nStationarity check")
        for v in vertices:
            out_v = sum(counts[e] for u, _, e, _ in edges if u == v)
            in_v = sum(counts[e] for _, w, e, _ in edges if w == v)
            print(f"{v}    out = {out_v:3d}    in = {in_v:3d}    diff = {out_v - in_v}")

        errors = [abs(P[e] - P_hat[e]) for e in EDGE_NAMES]
        print("\nDistance and entropy rate")
        print(f"Max absolute error = {max(errors):.8e}")
        print(f"L1 distance        = {sum(errors):.8e}")
        print(f"H(P_hat)           = {H_hat:.10f} bits/symbol")
        print(f"H(P)               = {H:.10f} bits/symbol")
        print("\nTarget transition matrix (x11, 110, 101)")
        print(chain["T_hat"])
        print("Fixed joint edge probability matrix (x11, 110, 101)")
        print(chain["P_n_matrix"])

    return {
        "mr": mr,
        "P_star": P_hat,
        "z_star": np.array([chain["z_star"]]),
        "lambda_star": chain["lambda_star"],
        "counts": np.array(list(counts.values())),
        "P_n": P,
        "P_n_matrix": chain["P_n_matrix"],
        "H_n": H,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="MR weak constraint for (3,2)-SWCC.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("delta", nargs="?", type=float, help="relative minimum distance")
    mode.add_argument("--table", action="store_true", help="show all default distances")
    parser.add_argument("--details", action="store_true", help="show checks for one delta")
    parser.add_argument("--allow-zero", action="store_true", help="allow zero edge counts")
    args = parser.parse_args(argv)

    delta = args.delta
    full_support = not args.allow_zero
    try:
        if delta is None and not args.table:
            if sys.stdin.isatty():
                value = input("Enter delta (press Enter for the table): ").strip()
            else:
                value = sys.stdin.readline().strip()
            delta = float(value) if value else None
        if delta is None:
            print_mr_table(require_full_support=full_support)
        else:
            run_example(delta, details=args.details, require_full_support=full_support)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    if "__file__" in globals():
        main()
    else:
        print_mr_table()
