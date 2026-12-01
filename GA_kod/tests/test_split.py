# tests/test_split.py      run:  python -m tests.test_split
"""
Correctness of the Split DP (Person 2): compare with brute force over ALL
2^(n-1) ways to cut a giant tour into consecutive routes.
"""
import itertools
import random

from src.instance import Instance
from src.solution import evaluate, check
from src.ga.split import (split, split_limited, split_penalized, routes_from_pred,
                          routes_from_layers, decode, INF)


def brute_force(tour, inst, K=None, lam=None, cap=None):
    """Best cut of `tour` into consecutive segments.
    lam=None: only capacity-feasible segments; else penalized cost."""
    n = len(tour)
    best, best_routes = INF, None
    for mask in range(1 << (n - 1)):
        cuts = [i + 1 for i in range(n - 1) if mask >> i & 1]
        bounds = [0] + cuts + [n]
        routes = [tour[a:b] for a, b in zip(bounds, bounds[1:])]
        if K is not None and len(routes) > K:
            continue
        loads = [sum(inst.demand[c] for c in r) for r in routes]
        if lam is None:
            if max(loads) > inst.Q:
                continue
            val = evaluate(inst, routes)
        else:
            if max(loads) > cap:
                continue
            val = evaluate(inst, routes) + lam * sum(max(0, l - inst.Q) for l in loads)
        if val < best - 1e-9:
            best, best_routes = val, routes
    return best, best_routes


def random_inst(n, rng, Q=100, penalty=150, K=None):
    coords = [(500, 500)] + [(rng.randint(0, 1000), rng.randint(0, 1000)) for _ in range(n)]
    demand = [0] + [rng.randint(1, 30) for _ in range(n)]
    return Instance("t", coords, demand, Q, K=K, penalty=penalty)


rng = random.Random(42)
checked = 0
for trial in range(300):
    n = rng.randint(1, 11)
    Q = rng.choice([30, 50, 100])
    inst = random_inst(n, rng, Q=Q)
    tour = list(range(1, n + 1))
    rng.shuffle(tour)

    # 1) unlimited split == brute force, and the routes really have that cost
    c, pred = split(tour, inst.dist, inst.demand, inst.Q)
    bf, _ = brute_force(tour, inst)
    assert abs(c - bf) < 1e-9, (tour, c, bf)
    routes = routes_from_pred(tour, pred)
    assert abs(evaluate(inst, routes) - c) < 1e-9
    assert check(inst, routes, reported_cost=c) == (True, "OK")

    # 2) K-limited split == brute force restricted to <= K routes
    K = rng.randint(1, n)
    ck, preds, kb = split_limited(tour, inst.dist, inst.demand, inst.Q, K)
    bfk, _ = brute_force(tour, inst, K=K)
    assert (ck == INF and bfk == INF) or abs(ck - bfk) < 1e-9, (tour, K, ck, bfk)
    if ck < INF:
        rk = routes_from_layers(tour, preds, kb)
        assert len(rk) <= K and abs(evaluate(inst, rk) - ck) < 1e-9

    # 3) penalized split == brute force with penalty
    lam, cap = rng.choice([0.5, 5.0, 50.0]), int(1.5 * inst.Q)
    cp, rp = split_penalized(tour, inst.dist, inst.demand, inst.Q, K, lam, cap)
    bfp, _ = brute_force(tour, inst, K=K, lam=lam, cap=cap)
    assert (cp == INF and bfp == INF) or abs(cp - bfp) < 1e-9, (tour, K, cp, bfp)

    # 4) decode: overload == 0  <=>  checker accepts (with fleet bound K)
    inst.K = K
    d, r, over = decode(tour, inst, lam=10.0)
    assert sorted(c for rr in r for c in rr) == sorted(tour)
    assert abs(evaluate(inst, r) - d) < 1e-9
    assert (over == 0) == check(inst, r)[0]
    checked += 1

print(f"Split tests passed on {checked} random tours ✅")
