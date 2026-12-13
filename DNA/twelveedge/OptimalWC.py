import numpy as np
from scipy.optimize import minimize

VERTICES = ["A", "T", "C", "G"]


def build_A_G(x):
    """4x4 tilted adjacency matrix A_{G; I_W}(x) in order (A, T, C, G)."""
    x1, x2, x3 = x  # x1: AC, x2: CG, x3: TG
    return np.array([
        [0.0, 1.0, 2.0 ** (-x1), 1.0],
        [1.0, 0.0, 1.0, 2.0 ** (-x3)],
        [1.0, 1.0, 0.0, 2.0 ** (-x2)],
        [1.0, 1.0, 1.0, 0.0],
    ], dtype=float)


def build_A_GxG(x, z):
    r"""16x16 tilted product matrix (A_G(x) \otimes A_G(x)) * diag(2^{-z * I(v1 != v2)})."""
    A_G = build_A_G(x)
    K = np.kron(A_G, A_G)

    col_scale = np.full(16, 2.0 ** (-z), dtype=float)
    for idx in (0, 5, 10, 15):  # Matching destination columns: AA, TT, CC, GG
        col_scale[idx] = 1.0

    return K * col_scale[np.newaxis, :]


def spectral_radius(M):
    """Largest real eigenvalue (Perron-Frobenius root) of M."""
    return float(np.max(np.real(np.linalg.eigvals(M))))


def markov_chain_from_x(x):
    """Recover P(x), H(P), and p = [P(AC), P(CG), P(TG)] via Appendix B."""
    A_G = build_A_G(x)

    eigvals_R, eigvecs_R = np.linalg.eig(A_G)
    idx_R = int(np.argmax(np.real(eigvals_R)))
    lam_G = float(np.real(eigvals_R[idx_R]))
    b = np.abs(np.real(eigvecs_R[:, idx_R]))

    eigvals_L, eigvecs_L = np.linalg.eig(A_G.T)
    idx_L = int(np.argmax(np.real(eigvals_L)))
    a = np.abs(np.real(eigvecs_L[:, idx_L]))

    pi = (a * b) / np.dot(a, b)

    P_cond = np.zeros((4, 4), dtype=float)
    for u in range(4):
        for v in range(4):
            if A_G[u, v] > 0:
                P_cond[u, v] = (A_G[u, v] * b[v]) / (lam_G * b[u])

    P_edge = pi[:, np.newaxis] * P_cond

    H_P = 0.0
    for u in range(4):
        for v in range(4):
            if P_edge[u, v] > 0:
                H_P -= P_edge[u, v] * np.log2(P_cond[u, v])

    # AC = (0, 2), CG = (2, 3), TG = (1, 3)
    p_target = np.array([P_edge[0, 2], P_edge[2, 3], P_edge[1, 3]], dtype=float)
    return P_edge, H_P, p_target


def compute_G_W(p_target, delta, x_init=None):
    """Solve inner dual problem: G_W(p, delta) = inf_{x in R^3, z >= 0} {2 p.x + delta*z + log2(lambda_{GxG}(x, z))}."""
    if x_init is None:
        x_init = np.zeros(3)
    params0 = np.array([x_init[0], x_init[1], x_init[2], 1.0], dtype=float)

    def objective(params):
        x = params[:3]
        z = max(0.0, params[3])
        lam_GxG = spectral_radius(build_A_GxG(x, z))
        return float(2.0 * np.dot(p_target, x) + delta * z + np.log2(lam_GxG))

    bounds = [(None, None), (None, None), (None, None), (0.0, None)]
    res = minimize(objective, params0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-12, "gtol": 1e-8})
    return float(res.fun), res.x[:3], float(res.x[3])


def solve_marcus_roth(delta):
    """Maximize R_W(p, delta) = 2*F_W(p) - G_W(p, delta) over p = (p_AC, p_CG, p_TG)."""
    def neg_rate(x_G):
        _, H_P, p_target = markov_chain_from_x(x_G)
        G_W_val, _, _ = compute_G_W(p_target, delta, x_init=x_G)
        return -(2.0 * H_P - G_W_val)

    res = minimize(neg_rate, np.zeros(3), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
    x_G_star = res.x
    P_star, F_W_star, p_star = markov_chain_from_x(x_G_star)
    G_W_star, x_GxG_star, z_star = compute_G_W(p_star, delta, x_init=x_G_star)
    R_star = 2.0 * F_W_star - G_W_star

    return p_star, P_star, R_star, F_W_star, G_W_star, x_G_star, x_GxG_star, z_star


if __name__ == "__main__":
    delta = 5/48 # Set your target relative distance delta = d / n

    p_star, P_star, R_star, F_W_star, G_W_star, x_G_star, x_GxG_star, z_star = solve_marcus_roth(delta)

    print(f"Target relative distance delta : {delta}")
    print(f"Optimal Rate R_W*(delta)       : {R_star:.6f}")
    print(f"F_W(p*) = H(P*)                : {F_W_star:.6f}")
    print(f"G_W(p*, delta)                 : {G_W_star:.6f}")
    print("\nOptimal Weak Constraints p*:")
    print(f"  p_AC* = {p_star[0]:.8f}")
    print(f"  p_CG* = {p_star[1]:.8f}")
    print(f"  p_TG* = {p_star[2]:.8f}")
