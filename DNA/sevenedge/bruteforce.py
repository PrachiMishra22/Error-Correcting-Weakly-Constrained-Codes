#This compute brute force rate for G^7 graph for the chosen n-integral stationary MC
import math
from collections import Counter

# ============================================================
# EXACT ENUMERATION OF ALL 2520 CODEWORDS FOR G_7 AT n = 20
# ============================================================

n = 20
root = "A"

# Edge multiplicities for G_7 at n = 20
m = {
    ("A", "T"): 4,
    ("A", "C"): 4,
    ("T", "A"): 2,
    ("T", "G"): 2,
    ("C", "A"): 2,
    ("C", "G"): 2,
    ("G", "A"): 4,
}

outgoing = {
    "A": ["T", "C"],
    "T": ["A", "G"],
    "C": ["A", "G"],
    "G": ["A"],
}

# Total remaining outgoing edges per vertex
rem_deg = {
    "A": 8,
    "T": 4,
    "C": 4,
    "G": 4,
}

codewords = []
current_labels = []


def backtrack(u, steps_left):
    if steps_left == 0:
        # Must end at root A and use all edges
        if u == root:
            codewords.append(tuple(current_labels))
        return

    for v in outgoing[u]:
        if m[(u, v)] > 0:
            # Prune if moving to root A early would stranded remaining edges at A
            if v == root and steps_left > 1 and rem_deg["A"] == 0:
                continue

            m[(u, v)] -= 1
            rem_deg[u] -= 1
            current_labels.append(v)

            backtrack(v, steps_left - 1)

            current_labels.pop()
            rem_deg[u] += 1
            m[(u, v)] += 1


print("Enumerating all valid WCC codewords for G_7 at n = 20...")
backtrack(root, n)

N = len(codewords)
print(f"Total distinct WCC codewords found: N = {N} (Expected: 2520)\n")

# ============================================================
# COMPUTE EXACT PAIRWISE HAMMING DISTANCE DISTRIBUTION
# ============================================================

# Convert characters to integers for fast comparison
char_map = {"A": 0, "T": 1, "C": 2, "G": 3}
int_codewords = [tuple(char_map[c] for c in cw) for cw in codewords]

dist_counts = Counter()

for i in range(N):
    cw1 = int_codewords[i]
    for j in range(i + 1, N):
        cw2 = int_codewords[j]
        dist = sum(a != b for a, b in zip(cw1, cw2))
        dist_counts[dist] += 1

print("Exact unordered pair counts by Hamming distance d_H:")
for dist in sorted(dist_counts.keys()):
    print(f"  d_H = {dist:2d}: {dist_counts[dist]:8d} pairs")

print("\n" + "=" * 75)
print(f"{'d':>3} | {'|E_bad(d)|':>12} | {'Z_inf = N + 2|E_bad|':>20} | {'Exact |C_EC|':>14} | {'Exact Rate R(d)':>15}")
print("=" * 75)

for d in range(1, n + 1):
    E_bad = sum(count for dist, count in dist_counts.items() if dist <= d)
    Z_inf = N + 2 * E_bad
    C_EC_exact = (N ** 2) / Z_inf
    R_exact = (1.0 / n) * math.log2(C_EC_exact)
    print(f"{d:3d} | {E_bad:12d} | {Z_inf:20d} | {C_EC_exact:14.4f} | {R_exact:15.10f}")