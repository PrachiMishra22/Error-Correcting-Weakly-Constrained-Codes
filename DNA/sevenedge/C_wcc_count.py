#This code compute |C_wcc|=Z_0 to be used in Algorithm 1, via BEST theorem
import math

# ============================================================
# G_7, n = 20
# ============================================================

n = 20
root = "A"

# n-integral edge probabilities P_n(e)
P = {
    "AT": 0.2,
    "AC": 0.2,

    "TA": 0.1,
    "TG": 0.1,

    "CA": 0.1,
    "CG": 0.1,

    "GA": 0.2
}

# ============================================================
# Convert P_n(e) into integer multiplicities m_e = P_n(e) n
# ============================================================

if n <= 0 or n % 10 != 0:
    raise ValueError("For these G_7 edge probabilities, n must be a positive multiple of 10.")

m = {
    e: round(P[e] * n)
    for e in P
}

# ============================================================
# Outgoing edges from each vertex
# ============================================================

outgoing = {
    "A": ["AT", "AC"],
    "T": ["TA", "TG"],
    "C": ["CA", "CG"],
    "G": ["GA"]
}

# ============================================================
# Vertex degrees d_v = sum_{e: sigma(e)=v} m_e
# ============================================================

d = {
    v: sum(m[e] for e in outgoing[v])
    for v in outgoing
}

# ============================================================
# The 4 rooted trees
#
# t[v] = tree edge e_t(v)
# ============================================================

trees = [
    {"T": "TA", "C": "CA", "G": "GA"},
    {"T": "TA", "C": "CG", "G": "GA"},

    {"T": "TG", "C": "CA", "G": "GA"},
    {"T": "TG", "C": "CG", "G": "GA"}
]

# ============================================================
# Common numerator: d_A! * (d_T-1)! * (d_C-1)! * (d_G-1)!
# ============================================================

numerator = (
    math.factorial(d["A"])
    * math.factorial(d["T"] - 1)
    * math.factorial(d["C"] - 1)
    * math.factorial(d["G"] - 1)
)

# ============================================================
# Compute C(t) for every tree
# ============================================================

tree_contributions = []

for i, tree in enumerate(trees, start=1):

    denominator = 1

    for e in outgoing["A"]:
        denominator *= math.factorial(m[e])

    for v in ["T", "C", "G"]:
        tree_edge = tree[v]
        for e in outgoing[v]:
            indicator = 1 if e == tree_edge else 0
            denominator *= math.factorial(m[e] - indicator)

    # Exact integer division //
    C_t = numerator // denominator

    tree_contributions.append(C_t)

    print(f"Tree {i:2d}: "
          f"T->{tree['T'][1]}, "
          f"C->{tree['C'][1]}, "
          f"G->{tree['G'][1]}")
    print(f"    C(t) = {C_t}")

# ============================================================
# Final |C_wcc| and Z_0 = |C_wcc|^2
# ============================================================

C_wcc = sum(tree_contributions)
Z_0 = C_wcc ** 2

print()
print("=" * 70)
print("RESULTS")
print("=" * 70)

print(f"d_A = {d['A']}")
print(f"d_T = {d['T']}")
print(f"d_C = {d['C']}")
print(f"d_G = {d['G']}")

print()
print(f"Numerator = {numerator}")
print()

print(f"|C_wcc| = {C_wcc}")
print(f"Z_0     = {Z_0}")
print()
