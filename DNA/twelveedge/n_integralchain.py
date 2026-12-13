import numpy as np
from scipy.optimize import root, milp, LinearConstraint, Bounds


# ============================================================
# 1. DEFINE G_12
# ============================================================

vertices = ["A", "T", "C", "G"]
idx = {v: i for i, v in enumerate(vertices)}

# Complete directed graph on {A,T,C,G}, without self-loops
edges = [
    ("A", "T", "AT"),
    ("A", "C", "AC"),
    ("A", "G", "AG"),

    ("T", "A", "TA"),
    ("T", "C", "TC"),
    ("T", "G", "TG"),

    ("C", "A", "CA"),
    ("C", "T", "CT"),
    ("C", "G", "CG"),

    ("G", "A", "GA"),
    ("G", "T", "GT"),
    ("G", "C", "GC"),
]


# ============================================================
# 2. WEAK CONSTRAINT
# ============================================================

target = {
    "AC": 0.08333331,
    "CG": 0.08333333,
    "TG": 0.08333338
}

# ============================================================
# 3. CHOOSE n
# ============================================================

n = 48
# ============================================================
# 4. WEIGHTED ADJACENCY MATRIX A(z)# ============================================================

def A_matrix(z):

    z1, z2, z3 = z

    A = np.array([
        [0.0, 1.0, z1, 1.0],
        [1.0, 0.0, 1.0, z3],
        [1.0, 1.0, 0.0, z2],
        [1.0, 1.0, 1.0, 0.0]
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

    # --------------------------------------------------------
    # Make both eigenvectors positive
    # --------------------------------------------------------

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
# 7. EQUATIONS FOR MAXENTROPIC MC
# ============================================================

def equations(theta):

    # z_i > 0 automatically
    z = np.exp(theta)

    P, _, _, _ = edge_probabilities(z)

    return np.array([
        P["AC"] - target["AC"],
        P["CG"] - target["CG"],
        P["TG"] - target["TG"]
    ])


# ============================================================
# 8. FIND MAXENTROPIC MC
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
        "The maxentropic solver did not converge."
    )

theta_star = solution.x
z_star = np.exp(theta_star)

P_star, lambda_star, x_star, y_star = \
    edge_probabilities(z_star)


# ============================================================
# 9. PRINT MAXENTROPIC CHAIN
# ============================================================

print("\nOptimal z:")

for i, z in enumerate(z_star, start=1):
    print(f"z{i} = {z:.12f}")

print("\nMaxentropic edge probabilities:")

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
# 10. COMPUTE MAXENTROPIC STATIONARY DISTRIBUTION
# ============================================================

pi_star = {}

for v in vertices:

    pi_star[v] = sum(
        P_star[label]
        for u, w, label in edges
        if u == v
    )

print("\nMaxentropic vertex marginals:")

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
# N_e = integer number of copies of edge e
#
# We want:
#
#       N_e / n approximately P_hat(e)
#
# subject to:
#
#       sum_e N_e = n
#
#       outgoing(v) = incoming(v)
#
# for every vertex.
#
# We minimize L1 distance:
#
#       sum_e |N_e - n P_hat(e)|
#
# ============================================================

m = len(edges)

desired_counts = np.array([
    n * P_star[label]
    for _, _, label in edges
])


# ------------------------------------------------------------
# Variables
#
# First m variables:
#       N_e
#
# Next m variables:
#       d_e
#
# where d_e >= |N_e - desired_counts[e]|
#
# ------------------------------------------------------------

num_variables = 2 * m


# Objective:
# minimize sum d_e
c = np.zeros(num_variables)
c[m:] = 1.0


# ------------------------------------------------------------
# Equality constraints
#
# 1. Total number of edges = n
#
# 2. Stationarity at every vertex
#
# ------------------------------------------------------------

A_eq = []
b_eq = []


# Total edge count
row = np.zeros(num_variables)

for e in range(m):
    row[e] = 1.0

A_eq.append(row)
b_eq.append(float(n))


# Stationarity constraints
#
# sum_out N_e - sum_in N_e = 0
#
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


# ------------------------------------------------------------
# Inequality constraints for absolute value
#
# d_e >= N_e - desired_e
#
# d_e >= desired_e - N_e
#
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Bounds
#
# N_e >= 0
# d_e >= 0
# ------------------------------------------------------------

lower_bounds = np.zeros(num_variables)

upper_bounds = np.full(
    num_variables,
    np.inf
)

bounds = Bounds(
    lower_bounds,
    upper_bounds
)


# ------------------------------------------------------------
# Integrality
#
# N_e must be integer.
#
# d_e does not need to be integer.
# ------------------------------------------------------------

integrality = np.zeros(num_variables)

integrality[:m] = 1


# ============================================================
# 12. SOLVE INTEGER PROBLEM
# ============================================================

print("\n================================================")
print("FINDING n-INTEGRAL STATIONARY CHAIN")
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
        "Could not find an n-integral stationary chain."
    )


# ============================================================
# 13. EXTRACT INTEGER EDGE COUNTS
# ============================================================

N = np.rint(
    result.x[:m]
).astype(int)
# ============================================================
# CHECK P_n(e) > 0 FOR EVERY EDGE
# ============================================================

zero_edges = []

for e, (_, _, label) in enumerate(edges):
    if N[e] <= 0:
        zero_edges.append(label)

if zero_edges:
    raise ValueError(
        "ERROR: No valid n-integral chain with P_n(e) > 0 "
        "for every edge.\n"
        f"Edges with zero probability: {zero_edges}\n"
        f"Requested n = {n}"
    )

# ============================================================
# 14. n-INTEGRAL MARKOV CHAIN
# ============================================================

P_n = {}

for e, (_, _, label) in enumerate(edges):

    P_n[label] = N[e] / n
    


# ============================================================
# 15. PRINT INTEGER COUNTS
# ============================================================

print("\n================================================")
print("INTEGER EDGE COUNTS N(e)")
print("================================================")

for e, (_, _, label) in enumerate(edges):

    print(
        f"N({label}) = {N[e]:4d}    "
        f"n P_hat({label}) = "
        f"{desired_counts[e]:10.6f}"
    )


print("\nTotal number of edges =", np.sum(N))
print("Required n =", n)


# ============================================================
# 16. PRINT n-INTEGRAL PROBABILITIES
# ============================================================

print("\n================================================")
print("n-INTEGRAL EDGE PROBABILITIES")
print("================================================")

for _, _, label in edges:

    print(
        f"P_n({label}) = "
        f"{P_n[label]:.12f}"
    )


print(
    "\nSum P_n(e) =",
    sum(P_n.values())
)


# ============================================================
# 17. CHECK STATIONARITY
# ============================================================

print("\n================================================")
print("STATIONARITY CHECK")
print("================================================")

max_stationarity_error = 0

for v in vertices:

    outgoing = 0
    incoming = 0

    for e, (u, w, label) in enumerate(edges):

        if u == v:
            outgoing += N[e]

        if w == v:
            incoming += N[e]

    difference = outgoing - incoming

    max_stationarity_error = max(
        max_stationarity_error,
        abs(difference)
    )

    print(
        f"{v}: "
        f"out = {outgoing}, "
        f"in = {incoming}, "
        f"difference = {difference}"
    )


print(
    "\nMaximum stationarity error =",
    max_stationarity_error
)


# ============================================================
# 18. CHECK CLOSENESS TO MAXENTROPIC CHAIN
# ============================================================

print("\n================================================")
print("DISTANCE FROM MAXENTROPIC CHAIN")
print("================================================")

errors = []

for _, _, label in edges:

    error = P_n[label] - P_star[label]

    errors.append(abs(error))

    print(
        f"{label}: "
        f"P_hat = {P_star[label]:.12f}, "
        f"P_n = {P_n[label]:.12f}, "
        f"difference = {error:+.12e}"
    )


print(
    "\nMaximum |P_n(e) - P_hat(e)| =",
    max(errors)
)

print(
    "L1 distance =",
    sum(errors)
)


# ============================================================
# 19. GC BALANCE OF n-INTEGRAL CHAIN
# ============================================================

gc_fraction = 0.0

for _, v, label in edges:

    if v in ["G", "C"]:
        gc_fraction += P_n[label]


print("\n================================================")
print("GC BALANCE")
print("================================================")

print(
    f"GC fraction of P_n = "
    f"{gc_fraction:.12f}"
)


# ============================================================
# 20. ENTROPY RATE OF n-INTEGRAL CHAIN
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


print("\n================================================")
print("ENTROPY RATE")
print("================================================")

print(
    f"H(P_hat) = ",
    end=""
)

H_hat = 0.0

for u, v, label in edges:

    p = P_star[label]

    if p > 0:

        H_hat -= p * np.log2(
            p / pi_star[u]
        )

print(f"{H_hat:.12f} bits/symbol")

print(
    f"H(P_n)   = "
    f"{H_n:.12f} bits/symbol"
)