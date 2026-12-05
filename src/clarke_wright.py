# src/clarke_wright.py
"""
Clarke–Wright savings heuristic (parallel version) for CVRP.

Idea:
    Start with one route per customer:  0 -> i -> 0   (n routes).
    Merging the route ending at i with the route starting at j saves
        s(i, j) = d(0, i) + d(0, j) - d(i, j)
    because we drop edges (i,0) and (0,j) and add edge (i,j).
    Process savings from largest to smallest; merge whenever it is feasible.

Complexity:
    savings list : n(n-1)/2 pairs            -> O(n^2)
    sorting      : O(n^2 log n^2) = O(n^2 log n)
    merging loop : each pair O(1) checks; a merge costs O(n) (list concat)
                   at most n-1 merges        -> O(n^2)
    total        : O(n^2 log n)
"""

from src.solution import evaluate


def savings_list(inst):
    """All pairs (s, i, j) with i < j, sorted by saving descending."""
    d = inst.dist
    n = inst.n
    sav = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            sav.append((d[0][i] + d[0][j] - d[i][j], i, j))
    # tie-break on (i, j) so the result is deterministic
    sav.sort(key=lambda t: (-t[0], t[1], t[2]))
    return sav


def clarke_wright(inst):
    """
    Returns (solution, cost). solution = list of routes, each a list of
    customer ids (depot not included).
    """
    n = inst.n
    Q = inst.Q
    dem = inst.demand

    # route_of[c] = id of the route that currently contains customer c
    route_of = list(range(n + 1))
    routes = {c: [c] for c in range(1, n + 1)}
    load = {c: dem[c] for c in range(1, n + 1)}

    for s, i, j in savings_list(inst):
        if s <= 0:
            break                       # remaining merges would not help
        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue                    # already in the same route
        if load[ri] + load[rj] > Q:
            continue                    # capacity violated

        A, B = routes[ri], routes[rj]
        # i and j must be endpoints (adjacent to the depot) of their routes
        if A[-1] == i and B[0] == j:
            merged = A + B
        elif A[0] == i and B[-1] == j:
            merged = B + A
        elif A[-1] == i and B[-1] == j:
            merged = A + B[::-1]
        elif A[0] == i and B[0] == j:
            merged = A[::-1] + B
        else:
            continue                    # i or j is an interior customer

        # keep route id ri, delete rj
        routes[ri] = merged
        load[ri] += load[rj]
        for c in B:
            route_of[c] = ri
        del routes[rj], load[rj]

    sol = list(routes.values())
    return sol, evaluate(inst, sol)


if __name__ == "__main__":
    import sys
    from src.parser import parse
    from src.solution import check, gap

    for path in sys.argv[1:] or ["instances/A-n32-k5.vrp"]:
        inst = parse(path)
        sol, cost = clarke_wright(inst)
        ok, msg = check(inst, sol, cost)
        g = gap(cost, inst.bks)
        gs = f"{g:.2f}%" if g is not None else "n/a"
        print(f"{inst.name:10s} cost={cost:6} routes={len(sol):2} K={inst.K} "
              f"gap={gs}  check={msg}")
