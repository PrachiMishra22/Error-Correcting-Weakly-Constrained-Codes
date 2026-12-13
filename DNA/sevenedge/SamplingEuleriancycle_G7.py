#This code implements Algorithm 2
import random
from collections import defaultdict


# ============================================================
# PRIMAL GRAPH G
# ============================================================

VERTICES = ["A", "T", "G", "C"]

P = {
    ("A", "T"): 0.200000000000,
    ("A", "C"): 0.200000000000,

    ("T", "A"): 0.100000000000,
    ("T", "G"): 0.100000000000,

    ("C", "A"): 0.100000000000,
    ("C", "G"): 0.100000000000,

    ("G", "A"): 0.200000000000,
}

# ============================================================
# CONSTRUCT THE MULTIGRAPH G_n
# ============================================================

def construct_multigraph(P, n):
    
    #Construct the multigraph G_n. Each directed edge (u,v) appears n*P(u,v) times. Every edge copy receives a unique ID.

    edge_copies = []
    outgoing = defaultdict(list)

    edge_id = 0

    for (u, v), p in P.items():

        multiplicity = int(n * p)

        for _ in range(multiplicity):
            edge = {"id": edge_id,"from": u,"to": v,}
            edge_copies.append(edge)
            outgoing[u].append(edge_id)
            edge_id += 1

    return edge_copies, outgoing

# ============================================================
# RANDOMIZED HIERHOLZER
# ============================================================

def randomized_hierholzer(edge_copies, outgoing, root="A"):
    
    # Generate an Eulerian cycle using Hierholzer's algorithm.
    unused = {}
    for v, edges in outgoing.items():
        unused[v] = list(edges)

    # Randomize the order of outgoing edge copies
    for v in unused:
        random.shuffle(unused[v])

    # Stack of vertices
    vertex_stack = [root]

    # Edge used to reach each vertex
    edge_stack = []

    # Final Eulerian cycle, constructed backwards
    circuit_edges = []

    while vertex_stack:

        v = vertex_stack[-1]

        if unused[v]:

            # Choose one unused outgoing edge
            eid = unused[v].pop()

            edge = edge_copies[eid]

            vertex_stack.append(edge["to"])
            edge_stack.append(eid)

        else:

            vertex_stack.pop()

            if edge_stack:
                eid = edge_stack.pop()
                circuit_edges.append(eid)

    # ========================================================
    # VALIDATE THAT ALL EDGE COPIES WERE USED
    # ========================================================

    if len(circuit_edges) != len(edge_copies):
        raise ValueError(
            f"Invalid Eulerian cycle: used {len(circuit_edges)} "
            f"of {len(edge_copies)} edges."
        )

    # Hierholzer constructs the circuit backwards
    circuit_edges.reverse()

    return circuit_edges


# ============================================================
# CONVERT EDGE SEQUENCE TO LABEL SEQUENCE
# ============================================================

def edge_ids_to_labels(edge_ids, edge_copies):
   
    if not edge_ids:
        raise ValueError("Eulerian cycle contains no edges.")

    labels = []

    # Append the destination of every edge, including
    # the terminal root vertex.
    for eid in edge_ids:
        labels.append(edge_copies[eid]["to"])

    return labels


# ============================================================
# GENERATE ONE VALID EULERIAN CYCLE
# ============================================================

def generate_cycle(edge_copies, outgoing, root="A"):
  
    # Generate one Eulerian cycle in G_n.
  

    edge_ids = randomized_hierholzer(edge_copies,outgoing,root=root)

    # Convert to label sequence
    labels = edge_ids_to_labels(edge_ids,edge_copies)
    return { "edges": edge_ids, "labels": labels}

# Construct G_n, generate one valid Eulerian cycle c0, and return the initial state X0 = (c0, c0).
def generate_initial_state(P, n, root="A"):
    
    edge_copies, outgoing = construct_multigraph(P, n)
    # state = generate_cycle(edge_copies,outgoing,root=root)   
    # X0 = {"cycle1": state, "cycle2": state}
    cycle1 = generate_cycle(edge_copies, outgoing, root=root)
    cycle2 = generate_cycle(edge_copies, outgoing, root=root)

    X0 = {
        "cycle1": cycle1,
        "cycle2": cycle2
    }

    return X0, edge_copies


# ============================================================
# TEST MODULE 1
# ============================================================

# ============================================================
# TEST MODULE 1
# ============================================================

if __name__ == "__main__":

    n = 110

    X0, edge_copies = generate_initial_state(
        P,
        n,
        root="A"
    )

    c1 = X0["cycle1"]
    c2 = X0["cycle2"]

    print("MODULE 1: Initial state generation")
    print("=" * 60)

    print("\nInitial state:")
    print("X0 = (c1, c2)")

    print("\nEulerian cycle c1:")
    print("Edge IDs:")
    print(c1["edges"])

    print("\nLabel sequence:")
    print(" -> ".join(c1["labels"]))

    print("\nEulerian cycle c2:")
    print("Edge IDs:")
    print(c2["edges"])

    print("\nLabel sequence:")
    print(" -> ".join(c2["labels"]))