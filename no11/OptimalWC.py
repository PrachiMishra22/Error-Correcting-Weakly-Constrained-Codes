#This code compute the optimal weak constraint for the no-11 constrained system  for edge (0-->0)
# and subsequently maxentropic MC and n-integral chain 
#We choose n_min=20, i.e. we find 20-integral Maarkov chain
import argparse
import numpy as np
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    milp,
    minimize,
    minimize_scalar,
    root,
)
# ============================================================
# 1. DEFINE NO-11 GRAPH G
# ============================================================

vertices = [0, 1]
idx = {v: i for i, v in enumerate(vertices)}

# (u, v, edge_name, edge_label)
edges = [
    (0, 0, "00", 0),
    (0, 1, "01", 1),
    (1, 0, "10", 0),
]
# ============================================================
# 2. MARCUS-ROTH DUAL FORMULA (OUTER OPTIMIZATION FOR p*)
# ============================================================

def spectral_radius(M):
    return float(np.max(np.real(np.linalg.eigvals(M))))


def log_lambda_f00(x):
    A = np.array([
        [2.0 ** (-x), 1.0],
        [1.0,         0.0],
    ])
    return np.log2(spectral_radius(A))


def log_lambda_g00(x, z):
    """Reduced 3x3 matrix A'_{G x G; g_00}(x, z) via Remark 3."""
    u = 2.0 ** (-x)
    v = 2.0 ** (-z)
    A_red = np.array([
        [u * u, 2.0 * u * v, 1.0],
        [u,               v, 0.0],
        [1.0,           0.0, 0.0],
    ])
    return np.log2(spectral_radius(A_red))


def inner_dual_F(p):
    res = minimize_scalar(
        lambda x: p * x + log_lambda_f00(x),
        bounds=(-30.0, 30.0),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(res.fun), float(res.x)


def inner_dual_G(p, delta, x_init=0.0):
    res = minimize(
        lambda xz: 2.0 * p * xz[0] + delta * xz[1] + log_lambda_g00(xz[0], xz[1]),
        x0=[x_init, 1.0],
        bounds=[(-30.0, 30.0), (0.0, 60.0)],
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12},
    )
    return float(res.fun), float(res.x[0]), float(res.x[1])


def outer_objective(p, delta):
    f_val, x_f = inner_dual_F(p)
    g_val, x_g, z_g = inner_dual_G(p, delta, x_init=x_f)
    return 2.0 * f_val - g_val, f_val, g_val, x_f, x_g, z_g


def solve_mr_optimal_p(delta, n_grid=80):
    if not (0.0 <= delta < 0.5):
        raise ValueError("For an interior optimal chain on no-11, use 0 <= delta < 0.5.")

    p_grid = np.linspace(1e-4, 1.0 - 1e-4, n_grid)
    vals = [outer_objective(p, delta)[0] for p in p_grid]
    best_idx = int(np.argmax(vals))

    left = p_grid[max(0, best_idx - 1)]
    right = p_grid[min(n_grid - 1, best_idx + 1)]
    res = minimize_scalar(
        lambda p: -outer_objective(p, delta)[0],
        bounds=(left, right),
        method="bounded",
        options={"xatol": 1e-9},
    )

    p_opt = float(res.x)
    rate, f_val, g_val, x_f, x_g, z_g = outer_objective(p_opt, delta)
    return {
        "delta": delta,
        "rate": max(0.0, rate),
        "p_opt": p_opt,
        "F_opt": f_val,
        "G_opt": g_val,
        "x_F": x_f,
        "x_G": x_g,
        "z_G": z_g,
        "kkt_gap": abs(x_f - x_g),
    }


# ============================================================
# 3. WEIGHTED ADJACENCY MATRIX A(z) & PERRON DATA
# ============================================================

def A_matrix(z):
    z1 = z[0]
    return np.array([
        [z1,  1.0],
        [1.0, 0.0],
    ])


def perron_data(z):
    A = A_matrix(z)

    # Right Perron eigenvector: A x = lambda x
    eigvals, eigvecs = np.linalg.eig(A)
    k = int(np.argmax(eigvals.real))
    lam = float(eigvals[k].real)
    x = eigvecs[:, k].real

    # Left Perron eigenvector: A^T y = lambda y
    eigvals_T, eigvecs_T = np.linalg.eig(A.T)
    kT = int(np.argmin(np.abs(eigvals_T - lam)))
    y = eigvecs_T[:, kT].real

    # Make both eigenvectors positive
    if np.sum(x) < 0:
        x = -x
    if np.sum(y) < 0:
        y = -y

    # Normalize y^T x = 1
    y = y / np.dot(y, x)
    return lam, x, y


def edge_probabilities(z):
    lam, x, y = perron_data(z)
    P = {}
    for u, v, name, _ in edges:
        weight = z[0] if name == "00" else 1.0
        P[name] = float((weight * y[idx[u]] * x[idx[v]]) / lam)
    return P, lam, x, y


# ============================================================
# 4. FIND MAXENTROPIC MC VIA ROOT SOLVER
# ============================================================

def solve_maxentropic_mc(target_p00):
    def equations(theta):
        z = np.exp(theta)
        P, _, _, _ = edge_probabilities(z)
        return np.array([P["00"] - target_p00])

    sol = root(equations, np.zeros(1))
    if not sol.success:
        raise RuntimeError(f"Maxentropic root solver failed: {sol.message}")

    z_star = np.exp(sol.x)
    P_star, lam_star, x_star, y_star = edge_probabilities(z_star)
    return P_star, z_star, lam_star


# ============================================================
# 5. MILP FOR CLOSEST n-INTEGRAL STATIONARY MC
# ============================================================

def solve_n_integral_milp(P_star, n, require_full_support=True):
    m = len(edges)
    if require_full_support and n < m:
        raise ValueError(f"Need n >= {m} for full support (P_n(e) > 0 for all edges).")

    desired_counts = np.array([n * P_star[name] for _, _, name, _ in edges])
    num_variables = 2 * m  # [N_0..N_{m-1}, d_0..d_{m-1}]

    # Objective: minimize sum d_e
    c = np.zeros(num_variables)
    c[m:] = 1.0

    # Equality constraints: total edges = n, flow conservation at each vertex
    A_eq = []
    b_eq = []

    row = np.zeros(num_variables)
    row[:m] = 1.0
    A_eq.append(row)
    b_eq.append(float(n))

    for v in vertices:
        row = np.zeros(num_variables)
        for e, (u, w, _, _) in enumerate(edges):
            if u == v:
                row[e] += 1.0
            if w == v:
                row[e] -= 1.0
        A_eq.append(row)
        b_eq.append(0.0)

    # Inequality constraints: d_e >= N_e - desired_e and d_e >= desired_e - N_e
    A_ub = []
    b_ub = []
    for e in range(m):
        row_pos = np.zeros(num_variables)
        row_pos[e] = 1.0
        row_pos[m + e] = -1.0
        A_ub.append(row_pos)
        b_ub.append(desired_counts[e])

        row_neg = np.zeros(num_variables)
        row_neg[e] = -1.0
        row_neg[m + e] = -1.0
        A_ub.append(row_neg)
        b_ub.append(-desired_counts[e])

    # Bounds: enforce N_e >= 1 directly if full support is required
    lower_bounds = np.zeros(num_variables)
    if require_full_support:
        lower_bounds[:m] = 1.0
    upper_bounds = np.full(num_variables, np.inf)

    integrality = np.zeros(num_variables)
    integrality[:m] = 1

    constraints = [
        LinearConstraint(np.array(A_eq), np.array(b_eq), np.array(b_eq)),
        LinearConstraint(np.array(A_ub), -np.inf, np.array(b_ub)),
    ]

    result = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"MILP failed: {result.message}")

    N = np.rint(result.x[:m]).astype(int)
    P_n = {name: N[e] / n for e, (_, _, name, _) in enumerate(edges)}
    return N, P_n, desired_counts


# ============================================================
# 6. ENTROPY RATE HELPER
# ============================================================

def entropy_rate(P):
    pi = {v: sum(P[name] for u, _, name, _ in edges if u == v) for v in vertices}
    H = 0.0
    for u, _, name, _ in edges:
        p = P[name]
        if p > 0:
            H -= p * np.log2(p / pi[u])
    return H, pi


# ============================================================
# 7. MAIN DRIVER
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="MR dual optimal P(00) + Perron-Frobenius/MILP closest n-integral MC for no-11."
    )
    parser.add_argument("delta", nargs="?", type=float, help="Relative minimum distance delta in [0, 0.5)")
    parser.add_argument("n", nargs="?", type=int, help="Blocklength n")
    parser.add_argument(
        "--allow-zero",
        action="store_true",
        help="Allow zero-count edges in the MILP (default enforces N_e >= 1)",
    )
    args = parser.parse_args()

    delta = args.delta if args.delta is not None else float(input("Enter delta (0 <= delta < 0.5): "))
    n = args.n if args.n is not None else int(input("Enter blocklength n: "))

    # Step A: MR dual optimization for optimal p* = P(00)
    mr = solve_mr_optimal_p(delta)

    print("\n================================================")
    print(f"MR DUAL RATE & OPTIMAL WEAK CONSTRAINT (delta = {delta})")
    print("================================================")
    print(f"MR GV Rate R_00(delta) = {mr['rate']:.12f}")
    print(f"Optimal p* = P*(00)    = {mr['p_opt']:.12f}")
    print(f"Inner duals            : F_00 = {mr['F_opt']:.8f}, G_00 = {mr['G_opt']:.8f}")
    print(f"Multipliers            : x_F = {mr['x_F']:.8f}, x_G = {mr['x_G']:.8f}, z_G = {mr['z_G']:.8f} (|xF-xG| = {mr['kkt_gap']:.2e})")

    # Step B: Maxentropic Markov chain via Perron-Frobenius + root
    P_star, z_star, _ = solve_maxentropic_mc(mr["p_opt"])
    H_hat, pi_star = entropy_rate(P_star)

    print("\n================================================")
    print("MAXENTROPIC MARKOV CHAIN (PERRON-FROBENIUS)")
    print("================================================")
    print(f"z1 = {z_star[0]:.12f}  (check 2^(-x_F) = {2.0 ** (-mr['x_F']):.12f})")
    for _, _, name, _ in edges:
        print(f"P_hat({name}) = {P_star[name]:.12f}")
    print(f"Sum P_hat(e) = {sum(P_star.values()):.12f}")
    for v in vertices:
        print(f"pi_hat({v})   = {pi_star[v]:.12f}")

    # Step C: Closest n-integral stationary chain via MILP
    N, P_n, desired_counts = solve_n_integral_milp(
        P_star, n, require_full_support=not args.allow_zero
    )
    H_n, pi_n = entropy_rate(P_n)

    print("\n================================================")
    print(f"CLOSEST {n}-INTEGRAL STATIONARY CHAIN (MILP)")
    print("================================================")
    for e, (_, _, name, _) in enumerate(edges):
        print(f"N({name}) = {N[e]:4d}    n P_hat({name}) = {desired_counts[e]:10.6f}    P_n({name}) = {P_n[name]:.12f}")
    print(f"Total edges = {np.sum(N)} (required n = {n})")

    print("\n--- Stationarity Check ---")
    for v in vertices:
        out_v = sum(N[e] for e, (u, _, _, _) in enumerate(edges) if u == v)
        in_v = sum(N[e] for e, (_, w, _, _) in enumerate(edges) if w == v)
        print(f"Vertex {v}: out = {out_v}, in = {in_v}, diff = {out_v - in_v}")

    errors = [abs(P_n[name] - P_star[name]) for _, _, name, _ in edges]
    print("\n--- Distance & Entropy Rate ---")
    print(f"Max |P_n(e) - P_hat(e)| = {max(errors):.12e}")
    print(f"L1 distance             = {sum(errors):.12e}")
    print(f"H(P_hat)                = {H_hat:.12f} bits/symbol")
    print(f"H(P_n)                  = {H_n:.12f} bits/symbol")


if __name__ == "__main__":
    main()