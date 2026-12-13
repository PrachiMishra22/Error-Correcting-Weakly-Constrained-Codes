import math

# ============================================================
# G_12, n = 48
# ============================================================

n = 48
root = "A"

# n-integral edge probabilities P_n(e)
P = {
    "AT": 0.083333333333,
    "AC": 0.083333333333,
    "AG": 0.083333333333,

    "TA": 0.083333333333,
    "TC": 0.083333333333,
    "TG": 0.083333333333,

    "CA": 0.083333333333,
    "CT": 0.083333333333,
    "CG": 0.083333333333,

    "GA": 0.083333333333,
    "GT": 0.083333333333,
    "GC": 0.083333333333
}

# ============================================================
# Convert P_n(e) into integer multiplicities m_e = P_n(e) n
# ============================================================

m = {
    e: round(P[e] * n)
    for e in P
}

# ============================================================
# Outgoing edges from each vertex
# ============================================================

outgoing = {
    "A": ["AT", "AC", "AG"],
    "T": ["TA", "TC", "TG"],
    "C": ["CA", "CT", "CG"],
    "G": ["GA", "GT", "GC"]
}

# ============================================================
# Vertex degrees d_v = sum_{e: sigma(e)=v} m_e
# ============================================================

d = {
    v: sum(m[e] for e in outgoing[v])
    for v in outgoing
}

# ============================================================
# The 16 rooted trees
#
# t[v] = tree edge e_t(v)
# ============================================================

trees = [
    {"T": "TA", "C": "CA", "G": "GA"},
    {"T": "TA", "C": "CA", "G": "GT"},
    {"T": "TA", "C": "CA", "G": "GC"},

    {"T": "TA", "C": "CT", "G": "GA"},
    {"T": "TA", "C": "CT", "G": "GT"},
    {"T": "TA", "C": "CT", "G": "GC"},

    {"T": "TA", "C": "CG", "G": "GA"},
    {"T": "TA", "C": "CG", "G": "GT"},

    {"T": "TC", "C": "CA", "G": "GA"},
    {"T": "TC", "C": "CA", "G": "GT"},
    {"T": "TC", "C": "CA", "G": "GC"},

    {"T": "TC", "C": "CG", "G": "GA"},

    {"T": "TG", "C": "CA", "G": "GA"},
    {"T": "TG", "C": "CA", "G": "GC"},

    {"T": "TG", "C": "CT", "G": "GA"},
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