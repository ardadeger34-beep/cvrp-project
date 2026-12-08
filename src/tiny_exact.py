# src/tiny_exact.py


import csv
import glob
import itertools
import os
import time

from src.solution import route_cost, route_load, check


def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        for g in range(len(p)):
            yield p[:g] + [[first] + p[g]] + p[g + 1:]
        yield [[first]] + p


def best_order(inst, group, cache):
    key = frozenset(group)
    if key not in cache:
        best_cost, best_route = None, None
        # plain brute force: all m! orders (a route and its reverse cost the
        # same, so half of them are redundant -- kept simple on purpose)
        for perm in itertools.permutations(group):
            c = route_cost(inst, list(perm))
            if best_cost is None or c < best_cost:
                best_cost, best_route = c, list(perm)
        cache[key] = (best_cost, best_route)
    return cache[key]


def solve_exact(inst):
    customers = list(range(1, inst.n + 1))
    cache = {}
    best_cost, best_routes = None, None
    seen = feasible = 0
    t0 = time.perf_counter()
    for p in partitions(customers):
        seen += 1
        if inst.K is not None and len(p) > inst.K:
            continue                                   # too many drones
        if any(route_load(inst, g) > inst.Q for g in p):
            continue                                   # a drone is overloaded
        feasible += 1
        cost, routes = 0, []
        for g in p:
            c, r = best_order(inst, g, cache)
            cost += c
            routes.append(r)
        if best_cost is None or cost < best_cost:
            best_cost, best_routes = cost, routes
    stats = {"partitions": seen, "feasible_partitions": feasible,
             "distinct_groups_solved": len(cache),
             "seconds": round(time.perf_counter() - t0, 3)}
    return best_cost, best_routes, stats


if __name__ == "__main__":
    from src.parser import parse

    os.makedirs("results", exist_ok=True)
    rows = []
    for path in sorted(glob.glob("instances/tiny/*.vrp")):
        inst = parse(path)
        cost, routes, st = solve_exact(inst)
        ok, msg = check(inst, routes, cost)
        print(f"{inst.name:20s} n={inst.n} K={inst.K} opt={cost:6} "
              f"partitions={st['partitions']:6} time={st['seconds']}s check={msg}")
        rows.append({"instance": inst.name, "n": inst.n, "K": inst.K, "opt": cost,
                     "routes": " | ".join(" ".join(map(str, r)) for r in routes),
                     **st})
    with open("results/tiny_optima.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("-> results/tiny_optima.csv")
