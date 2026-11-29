# src/solution.py
"""
Solution format: list[list[int]]   e.g. [[3, 7, 1], [5, 2]]
- Each inner list is one route (one drone).
- The depot (0) is NOT written in the routes; every route implicitly
  starts and ends at the depot.
- Customer ids are 1..n.
"""

import numbers

TOL = 1e-6   # tolerance for floating-point comparisons


def route_cost(inst, route):
    """Cost of a single route: 0 -> r[0] -> ... -> r[-1] -> 0.  O(len(route))"""
    if not route:
        return 0
    d = inst.dist
    cost = d[0][route[0]]                      # leave the depot
    for a, b in zip(route, route[1:]):         # consecutive customers
        cost += d[a][b]
    cost += d[route[-1]][0]                    # return to the depot
    return cost


def route_load(inst, route):
    """Total demand served by a route.  O(len(route))"""
    return sum(inst.demand[c] for c in route)


def evaluate(inst, sol):
    """Total distance of a solution (full re-evaluation).  O(n)"""
    return sum(route_cost(inst, r) for r in sol)


def check(inst, sol, reported_cost=None):
    """
    Independent feasibility checker (Sections 2 and 5 of the project spec).
    Returns: (True, "OK")  or  (False, "description of the violation")
    Checks:
      1) format: every route is a non-empty list, ids are in 1..n
      2) every customer is visited exactly once
      3) every route's load is <= Q
      4) number of routes is <= K   (if K is known)
      5) reported cost == cost recomputed from scratch   (if given)
    """
    n = inst.n
    seen = [0] * (n + 1)

    # 1) format + 2) visit counts
    for k, route in enumerate(sol):
        if len(route) == 0:
            return False, f"Route {k} is empty"
        for c in route:
            if not isinstance(c, numbers.Integral) or c < 1 or c > n:
                return False, f"Route {k}: invalid customer id {c!r} (must be in 1..{n})"
            seen[c] += 1

    missing = [c for c in range(1, n + 1) if seen[c] == 0]
    if missing:
        return False, f"Customers not visited: {missing}"
    duplicate = [c for c in range(1, n + 1) if seen[c] > 1]
    if duplicate:
        return False, f"Customers visited more than once: {duplicate}"

    # 3) capacity
    for k, route in enumerate(sol):
        load = route_load(inst, route)
        if load > inst.Q:
            return False, f"Route {k}: load {load} > Q = {inst.Q}"

    # 4) fleet size
    if inst.K is not None and len(sol) > inst.K:
        return False, f"Number of routes {len(sol)} > K = {inst.K}"

    # 5) cost
    if reported_cost is not None:
        true_cost = evaluate(inst, sol)
        if abs(true_cost - reported_cost) > TOL:
            return False, f"Reported cost {reported_cost} != recomputed cost {true_cost}"

    return True, "OK"


def gap(cost, bks):
    """Gap (%) = 100 * (cost - BKS) / BKS   (Task 7). Returns None if BKS is unknown."""
    if bks is None:
        return None
    return 100.0 * (cost - bks) / bks
