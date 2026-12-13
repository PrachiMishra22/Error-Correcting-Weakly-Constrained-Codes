#This generates a random maxentropic MC and n-integral stationary MC for weak constraints on edges  "AC": 0.20,
#"CG": 0.10, "TG": 0.10. 
#Here, weak constraints are chosen randomly
import numpy as np
from scipy.optimize import root, milp, LinearConstraint, Bounds


# ============================================================
# 1. DEFINE G_7
# ============================================================

vertices = ["A", "T", "C", "G"]
idx = {v: i for i, v in enumerate(vertices)}

# G_7
edges = [
    ("A", "T", "AT"),
    ("T", "A", "TA"),
    ("A", "C", "AC"),
    ("C", "A", "CA"),
    ("C", "G", "CG"),
    ("G", "A", "GA"),
    ("T", "G", "TG"),
]


# ============================================================
# 2. WEAK CONSTRAINTS
# ============================================================

target = {
    "AC": 0.20,
    "CG": 0.10,
    "TG": 0.10
}


# ============================================================
# 3. CHOOSE BLOCK LENGTH n
# ============================================================

n = 10


# ============================================================
# 4. WEIGHTED ADJACENCY MATRIX A(z)
# ============================================================

def A_matrix(z):

    z1, z2, z3 = z

    A = np.array([
        [0.0, 1.0, z1, 0.0],
        [1.0, 0.0, 0.0, z3],
        [1.0, 0.0, 0.0, z2],
        [1.0, 0.0, 0.0, 0.0]
    ])

    return A


# ============================================================
# 5. PERRON DATA
# ============================================================

def perron_data(z):

    A = A_matrix(z)

    # --------------------------------------------------------
    # Right Perron eigenvector
    # A x = lambda x
    # --------------------------------------------------------

    eigvals, eigvecs = np.linalg.eig(A)

    k = np.argmax(eigvals.real)

    lam = eigvals[k].real
    x = eigvecs[:, k].real

    # --------------------------------------------------------
    # Left Perron eigenvector
    # A^T y = lambda y
    # --------------------------------------------------------

    eigvals_T, eigvecs_T = np.linalg.eig(A.T)

    kT = np.argmin(np.abs(eigvals_T - lam))

    y = eigvecs_T[:, kT].real

    # Make both vectors positive
    if np.sum(x) < 0:
        x = -x

    if np.sum(y) < 0:
        y = -y

    # Normalize y^T x = 1
    y = y / np.dot(y, x)

    return lam, x, y


# ============================================================
# 6. COMPUTE EDGE PROBABILITIES P_z(e)
# ============================================================

def edge_probabilities(z):

    lam, x, y = perron_data(z)

    P = {}

    for u, v, label in edges:

        if label == "AC":
            weight = z[0]

        elif label == "CG":
            weight = z[1]

        elif label == "TG":
            weight = z[2]

        else:
            weight = 1.0

        P[label] = (
            weight
            * y[idx[u]]
            * x[idx[v]]
            / lam
        )

    return P, lam, x, y


# ============================================================
# 7. MAXENTROPIC EQUATIONS
# ============================================================

def equations(theta):

    # theta = log(z)
    # This guarantees z_i > 0.

    z = np.exp(theta)

    P, _, _, _ = edge_probabilities(z)

    return np.array([
        P["AC"] - target["AC"],
        P["CG"] - target["CG"],
        P["TG"] - target["TG"]
    ])


# ============================================================
# 8. FIND MAXENTROPIC CHAIN
# ============================================================

print("\n================================================")
print("MAXENTROPIC MARKOV CHAIN")
print("================================================")

theta0 = np.zeros(3)

solution = root(equations, theta0)

print("Success:", solution.success)
print("Message:", solution.message)

if not solution.success:
    raise RuntimeError(
        "Maxentropic solver did not converge."
    )

theta_star = solution.x
z_star = np.exp(theta_star)

P_star, lambda_star, x_star, y_star = \
    edge_probabilities(z_star)


# ============================================================
# 9. PRINT MAXENTROPIC CHAIN
# ============================================================

print("\n================================================")
print("OPTIMAL z")
print("================================================")

for i, z in enumerate(z_star, start=1):
    print(f"z{i} = {z:.12f}")


print("\n================================================")
print("MAXENTROPIC EDGE PROBABILITIES")
print("================================================")

for _, _, label in edges:
    print(
        f"P_hat({label}) = "
        f"{P_star[label]:.12f}"
    )

print(
    "\nSum P_hat(e) =",
    sum(P_star.values())
)


# ============================================================
# 10. MAXENTROPIC STATIONARY DISTRIBUTION
# ============================================================

pi_star = {}

for v in vertices:

    pi_star[v] = sum(
        P_star[label]
        for u, w, label in edges
        if u == v
    )

print("\n================================================")
print("MAXENTROPIC STATIONARY DISTRIBUTION")
print("================================================")

for v in vertices:
    print(
        f"pi_hat({v}) = "
        f"{pi_star[v]:.12f}"
    )


# ============================================================
# 11. INTEGER OPTIMIZATION
#
# Variables:
#
# N(e) = integer edge multiplicity
#
# d(e) = auxiliary variable for absolute deviation
#
# Minimize:
#
#       sum_e |N(e) - n P_hat(e)|
#
# subject to:
#
#       sum_e N(e) = n
#
#       outgoing(v) = incoming(v)
#
#       N(e) >= 1
#
# ============================================================

m = len(edges)

desired_counts = np.array([
    n * P_star[label]
    for _, _, label in edges
])


# ------------------------------------------------------------
# Variables:
#
# N_0,...,N_{m-1}
# d_0,...,d_{m-1}
# ------------------------------------------------------------

num_variables = 2 * m


# ------------------------------------------------------------
# Objective:
# minimize sum d_e
# ------------------------------------------------------------

c = np.zeros(num_variables)

c[m:] = 1.0


# ============================================================
# 12. EQUALITY CONSTRAINTS
# ============================================================

A_eq = []
b_eq = []


# ------------------------------------------------------------
# Total number of edges = n
# ------------------------------------------------------------

row = np.zeros(num_variables)

for e in range(m):
    row[e] = 1.0

A_eq.append(row)
b_eq.append(float(n))


# ------------------------------------------------------------
# Stationarity:
#
# sum_out N(e) = sum_in N(e)
# ------------------------------------------------------------

for v in vertices:

    row = np.zeros(num_variables)

    for e, (u, w, label) in enumerate(edges):

        if u == v:
            row[e] += 1.0

        if w == v:
            row[e] -= 1.0

    A_eq.append(row)
    b_eq.append(0.0)


A_eq = np.array(A_eq)
b_eq = np.array(b_eq)


# ============================================================
# 13. ABSOLUTE-VALUE CONSTRAINTS
# ============================================================

A_ub = []
b_ub = []

for e in range(m):

    # N_e - d_e <= desired_e

    row = np.zeros(num_variables)

    row[e] = 1.0
    row[m + e] = -1.0

    A_ub.append(row)
    b_ub.append(desired_counts[e])

    # -N_e - d_e <= -desired_e

    row = np.zeros(num_variables)

    row[e] = -1.0
    row[m + e] = -1.0

    A_ub.append(row)
    b_ub.append(-desired_counts[e])


A_ub = np.array(A_ub)
b_ub = np.array(b_ub)


# ============================================================
# 14. BOUNDS
# ============================================================

# First m variables are N(e)
# Last m variables are d(e)

lower_bounds = np.zeros(num_variables)

# IMPORTANT:
# Every edge must occur at least once.
lower_bounds[:m] = 1

upper_bounds = np.full(
    num_variables,
    np.inf
)

bounds = Bounds(
    lower_bounds,
    upper_bounds
)


# ============================================================
# 15. INTEGRALITY
# ============================================================

integrality = np.zeros(num_variables)

# N(e) must be integer
integrality[:m] = 1

# d(e) can remain continuous
integrality[m:] = 0


# ============================================================
# 16. SOLVE MILP
# ============================================================

print("\n================================================")
print("FINDING n-INTEGRAL CHAIN")
print("================================================")

constraints = [

    LinearConstraint(
        A_eq,
        b_eq,
        b_eq
    ),

    LinearConstraint(
        A_ub,
        -np.inf,
        b_ub
    )
]


result = milp(
    c=c,
    integrality=integrality,
    bounds=bounds,
    constraints=constraints
)


if not result.success:

    print("MILP failed.")
    print("Message:", result.message)

    raise RuntimeError(
        "Could not find n-integral stationary chain."
    )


# ============================================================
# 17. INTEGER EDGE COUNTS
# ============================================================

N = np.rint(
    result.x[:m]
).astype(int)


print("\n================================================")
print("INTEGER EDGE COUNTS")
print("================================================")

for e, (_, _, label) in enumerate(edges):

    print(
        f"N({label}) = {N[e]:3d}    "
        f"n P_hat({label}) = "
        f"{desired_counts[e]:.8f}"
    )

print("\nTotal edge count =", np.sum(N))
print("Required n       =", n)


# ============================================================
# 18. n-INTEGRAL CHAIN
# ============================================================

P_n = {}

for e, (_, _, label) in enumerate(edges):

    P_n[label] = N[e] / n


print("\n================================================")
print("n-INTEGRAL EDGE PROBABILITIES")
print("================================================")

for e, (_, _, label) in enumerate(edges):

    print(
        f"P_n({label}) = "
        f"{N[e]}/{n} = "
        f"{P_n[label]:.12f}"
    )


print(
    "\nSum P_n(e) =",
    sum(P_n.values())
)


# ============================================================
# 19. EXACT n-INTEGRALITY CHECK
# ============================================================

print("\n================================================")
print("n-INTEGRALITY CHECK")
print("================================================")

for e, (_, _, label) in enumerate(edges):

    assert N[e] >= 1
    assert N[e] == int(N[e])

    print(
        f"{label}: "
        f"N({label}) = {N[e]} "
        f">= 1"
    )

print("\nEvery edge has positive integer multiplicity.")


# ============================================================
# 20. STATIONARITY CHECK
# ============================================================

print("\n================================================")
print("STATIONARITY CHECK")
print("================================================")

for v in vertices:

    outgoing = 0
    incoming = 0

    for e, (u, w, label) in enumerate(edges):

        if u == v:
            outgoing += N[e]

        if w == v:
            incoming += N[e]

    print(
        f"{v}: "
        f"outgoing = {outgoing}, "
        f"incoming = {incoming}, "
        f"difference = {outgoing - incoming}"
    )


# ============================================================
# 21. WEAK CONSTRAINT CHECK
# ============================================================

print("\n================================================")
print("WEAK CONSTRAINT CHECK")
print("================================================")

for label, desired in target.items():

    actual = P_n[label]

    print(
        f"P_n({label}) = {actual:.12f}   "
        f"target = {desired:.12f}   "
        f"difference = {actual - desired:+.3e}"
    )


# ============================================================
# 22. DISTANCE FROM MAXENTROPIC CHAIN
# ============================================================

print("\n================================================")
print("DISTANCE FROM MAXENTROPIC CHAIN")
print("================================================")

max_error = 0.0
l1_error = 0.0

for _, _, label in edges:

    error = abs(
        P_n[label] - P_star[label]
    )

    max_error = max(max_error, error)
    l1_error += error

    print(
        f"{label}: "
        f"P_hat = {P_star[label]:.12f}, "
        f"P_n = {P_n[label]:.12f}, "
        f"|difference| = {error:.12e}"
    )


print(
    "\nMaximum error =",
    max_error
)

print(
    "L1 error =",
    l1_error
)


# ============================================================
# 23. GC BALANCE
#
# L(e) = terminal vertex of e
# ============================================================

gc_fraction = 0.0

for u, v, label in edges:

    if v in ["G", "C"]:
        gc_fraction += P_n[label]


print("\n================================================")
print("GC BALANCE")
print("================================================")

print(
    f"GC fraction = "
    f"{gc_fraction:.12f}"
)


# ============================================================
# 24. ENTROPY RATE OF n-INTEGRAL CHAIN
# ============================================================

H_n = 0.0

for u, v, label in edges:

    p = P_n[label]

    if p > 0:

        pi_u = sum(
            P_n[label2]
            for u2, v2, label2 in edges
            if u2 == u
        )

        H_n -= p * np.log2(
            p / pi_u
        )


# Entropy of maxentropic chain
H_star = 0.0

for u, v, label in edges:

    p = P_star[label]

    if p > 0:

        H_star -= p * np.log2(
            p / pi_star[u]
        )


print("\n================================================")
print("ENTROPY RATE")
print("================================================")

print(
    f"H(P_hat) = "
    f"{H_star:.12f} bits/symbol"
)

print(
    f"H(P_n)   = "
    f"{H_n:.12f} bits/symbol"
)