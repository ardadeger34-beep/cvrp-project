"""
GA operators on giant tours (permutations of customers 1..n).

Selection : k-tournament (default binary, k=2)       O(k)
Crossover : Order Crossover OX (Davis 1985)          O(n)
Mutation  : swap / inversion / insertion             O(1) / O(n) / O(n)
Diversity : broken-pairs distance between two tours  O(n)
"""
from __future__ import annotations


def tournament(costs, rng, k=2):
    """Return the index of the best of k randomly drawn individuals."""
    n = len(costs)
    best = rng.randrange(n)
    for _ in range(k - 1):
        c = rng.randrange(n)
        if costs[c] < costs[best]:
            best = c
    return best


def order_crossover(p1, p2, rng):
    """OX: copy p1[a..b] to the child at the same positions, then fill the
    remaining positions, starting after b, with the missing customers in the
    order they appear in p2 (also starting after b, wrapping around).
    The child is always a valid permutation."""
    n = len(p1)
    if n < 2:
        return list(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    used = set(p1[a:b + 1])
    pos = (b + 1) % n
    for k in range(n):
        g = p2[(b + 1 + k) % n]
        if g not in used:
            child[pos] = g
            pos = (pos + 1) % n
    return child


def swap_mutation(t, rng):
    i, j = rng.sample(range(len(t)), 2)
    t[i], t[j] = t[j], t[i]


def inversion_mutation(t, rng):
    i, j = sorted(rng.sample(range(len(t)), 2))
    t[i:j + 1] = t[i:j + 1][::-1]


def insertion_mutation(t, rng):
    i, j = rng.sample(range(len(t)), 2)
    g = t.pop(i)
    t.insert(j, g)


MUTATIONS = {
    "swap": swap_mutation,
    "inversion": inversion_mutation,
    "insertion": insertion_mutation,
}


def mutate(t, rng, kind="mixed"):
    """In-place mutation. kind='mixed' picks one of the three uniformly."""
    if len(t) < 2:
        return
    if kind == "mixed":
        kind = rng.choice(("swap", "inversion", "insertion"))
    MUTATIONS[kind](t, rng)


def broken_pairs_distance(t1, t2):
    """Fraction of adjacencies (undirected, depot-wrapped) of t1 that are not
    present in t2. 0 = same tour (or its reverse), 1 = nothing shared."""
    n = len(t1)
    if n < 2:
        return 0.0
    adj = set()
    seq2 = [0] + list(t2) + [0]
    for a, b in zip(seq2, seq2[1:]):
        adj.add((a, b) if a < b else (b, a))
    seq1 = [0] + list(t1) + [0]
    broken = 0
    for a, b in zip(seq1, seq1[1:]):
        if ((a, b) if a < b else (b, a)) not in adj:
            broken += 1
    return broken / (n + 1)
