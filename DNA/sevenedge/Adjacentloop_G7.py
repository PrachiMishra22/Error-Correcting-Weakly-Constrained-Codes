#This code implements Algorithm 3
import random
import math


# ============================================================
# HAMMING DISTANCE
# ============================================================

def hamming_distance(labels1, labels2):
    
    if len(labels1) != len(labels2):
        raise ValueError(
            "Label sequences must have the same length."
        )

    return sum(a != b for a, b in zip(labels1, labels2))


# ============================================================
# ENERGY
# ============================================================

def energy(labels1, labels2, d):
    
    # Compute the energy E(x) = max{0, d_H(c1,c2) - d}.
  
    distance = hamming_distance(labels1, labels2)

    return max(0, distance - d)


# ============================================================
# MH ACCEPTANCE PROBABILITY
# ============================================================

def mh_acceptance_probability(current_labels1,current_labels2,proposed_labels1,proposed_labels2,d,beta):

    current_energy = energy(current_labels1,current_labels2,d)

    proposed_energy = energy(proposed_labels1,proposed_labels2,d)

    delta_energy = proposed_energy - current_energy

    if delta_energy <= 0:
        acceptance_probability = 1.0
    else:
        acceptance_probability = math.exp(-beta * delta_energy)

    return (current_energy,proposed_energy,acceptance_probability)


# ============================================================
# IMPORT MODULE 1
# ============================================================

from SamplingEuleriancycle_G7 import (P,generate_initial_state,edge_ids_to_labels)


# ============================================================
# ADJACENT LOOP SWAP
# ============================================================

def adjacent_loop_swap(state, edge_copies, root="A"):
    edges = state["edges"]
    labels = state["labels"]

    n_edges = len(edges)

    # --------------------------------------------------------
    # 1. Choose a vertex
    # --------------------------------------------------------
    # Select a vertex uniformly from V(G)
    V_G= ["A", "T", "G", "C"] 
    v = random.choice(V_G)

    # --------------------------------------------------------
    # 2. Find all entries into v
    # --------------------------------------------------------

    occurrences = [i for i in range(n_edges) if labels[i] == v]
    if v == root:
        occurrences = [-1] + occurrences

    m_v = len(occurrences)

    if m_v < 3:
        raise ValueError(
            f"Vertex {v} has only {m_v} visits. "
            "At least 3 visits are required."
        )

    # --------------------------------------------------------
    # 3. Choose two adjacent loops
    # --------------------------------------------------------

    k = random.randint(0, m_v - 3)

    i1 = occurrences[k]
    i2 = occurrences[k + 1]
    i3 = occurrences[k + 2]
    # --------------------------------------------------------
    # 4. Extract the two adjacent loops
    # --------------------------------------------------------

    # edges[i1] enters v.
    # The first loop starts with the next edge, which leaves v,
    # and ends with edges[i2], which enters v.
    L1 = edges[i1 + 1 : i2 + 1]

    # The second loop starts with the edge leaving v after i2
    # and ends with edges[i3], which enters v.
    L2 = edges[i2 + 1 : i3 + 1]

    # --------------------------------------------------------
    # 5. Swap L1 and L2
    # --------------------------------------------------------

    proposed_edges = (edges[:i1 + 1]+ L2+ L1+ edges[i3 + 1:])

    # --------------------------------------------------------
    # 6. Convert proposed edge sequence to labels
    # --------------------------------------------------------

    proposed_labels = edge_ids_to_labels(proposed_edges,edge_copies)

    # --------------------------------------------------------
    # 7. Check whether the label sequence changed
    # --------------------------------------------------------

    same_labels = (proposed_labels == labels)

    # --------------------------------------------------------
    # 8. Construct proposed state
    # --------------------------------------------------------

    if same_labels:
        # The swap changes only the edge-copy representation,
        # not the codeword. Therefore, at the MCMC state level,
        # the proposal is the current state itself.
        proposed_state = state
        
        
    else:
        proposed_state = {
            "edges": proposed_edges,
            "labels": proposed_labels
        }

    return proposed_state, v, k, L1, L2, same_labels


# ============================================================
# ONE MH STEP
# ============================================================

def mh_step(state1,state2,edge_copies,d,beta,root="A"):

    # --------------------------------------------------------
    # 1. Choose which codeword to update
    # --------------------------------------------------------

    update_first = random.random() < 0.5

    # --------------------------------------------------------
    # 2. Perform ONE adjacent-loop proposal
    # --------------------------------------------------------

    if update_first:
        (proposed_state,v,k,L1,L2,same_labels) = adjacent_loop_swap(state1,edge_copies,root=root)

        proposed_state1 = proposed_state
        proposed_state2 = state2

    else:

        (proposed_state,v,k,L1,L2,same_labels) = adjacent_loop_swap(state2,edge_copies,root=root)

        proposed_state1 = state1
        proposed_state2 = proposed_state

    # --------------------------------------------------------
    # 3. Compute MH acceptance probability
    # --------------------------------------------------------

    (
        current_energy,
        proposed_energy,
        acceptance_probability
    ) = mh_acceptance_probability(
        current_labels1=state1["labels"],
        current_labels2=state2["labels"],
        proposed_labels1=proposed_state1["labels"],
        proposed_labels2=proposed_state2["labels"],
        d=d,
        beta=beta
    )

    # --------------------------------------------------------
    # 4. Accept / reject
    # --------------------------------------------------------

    u = random.random()

    if u <= acceptance_probability:

        return proposed_state1, proposed_state2

    else:

        return state1, state2


# ============================================================
# TAU-STEP MH SAMPLER (WITH SAMPLED ENERGY LOGGING)
# ============================================================

# ============================================================
# TAU-STEP MH SAMPLER
# ============================================================

def run_mh(initial_state1, initial_state2, edge_copies, beta, d, tau, root="A"):

    # --------------------------------------------------------
    # x_0
    # --------------------------------------------------------

    current_state1 = initial_state1
    current_state2 = initial_state2

    # --------------------------------------------------------
    # Perform tau MH steps
    # --------------------------------------------------------

    for _ in range(tau):
        (current_state1, current_state2) = mh_step(
            current_state1, current_state2, edge_copies, d=d, beta=beta, root=root
        )

    # --------------------------------------------------------
    # Return x_tau
    # --------------------------------------------------------

    return current_state1, current_state2
