# tests/test_ga.py      run:  python -m tests.test_ga
"""
GA tests (Person 2):
  * operators always return valid permutations
  * local-search moves: reported gain == real change of the penalized cost
  * GA reaches the exact optimum on tiny instances (n = 7, 8, 9)

`exact_cvrp` below is a small test-only exact solver (Held-Karp per subset +
set-partition DP). The official ground truth for the report comes from
Person 1's tiny-instance solver; both must give the same optimum.
"""
import math
import random

from src.instance import Instance
from src.solution import evaluate, check
from src.ga import GAParams, GeneticAlgorithm
from src.ga.operators import order_crossover, mutate, broken_pairs_distance
from src.ga.local_search import improve, neighbour_lists


def exact_cvrp(inst):
    n, Q, K, d, q = inst.n, inst.Q, inst.K, inst.dist, inst.demand
    full = (1 << n) - 1
    # Held-Karp: H[S][j] = shortest path 0 -> (all of S) ending in j
    INF = math.inf
    H = [[INF] * n for _ in range(1 << n)]
    for j in range(n):
        H[1 << j][j] = d[0][j + 1]
    for S in range(1, 1 << n):
        for j in range(n):
            h = H[S][j]
            if h == INF:
                continue
            for k in range(n):
                if not S >> k & 1:
                    T = S | 1 << k
                    v = h + d[j + 1][k + 1]
                    if v < H[T][k]:
                        H[T][k] = v
    route = [INF] * (1 << n)
    for S in range(1, 1 << n):
        if sum(q[j + 1] for j in range(n) if S >> j & 1) <= Q:
            route[S] = min(H[S][j] + d[j + 1][0] for j in range(n) if S >> j & 1)
    # F[k][S] = best cost to serve S with exactly k routes
    F = [[INF] * (1 << n) for _ in range(K + 1)]
    F[0][0] = 0
    for k in range(1, K + 1):
        for S in range(1, 1 << n):
            low = S & -S
            T = S
            while T:                      # subsets T of S containing the lowest bit
                if T & low and route[T] < INF and F[k - 1][S ^ T] < INF:
                    v = F[k - 1][S ^ T] + route[T]
                    if v < F[k][S]:
                        F[k][S] = v
                T = (T - 1) & S
    return min(F[k][full] for k in range(1, K + 1))


def tiny_instance(n, seed, Q=100, penalty=150):
    rng = random.Random(seed)
    coords = [(500, 500)] + [(rng.randint(0, 1000), rng.randint(0, 1000)) for _ in range(n)]
    demand = [0] + [rng.randint(1, 30) for _ in range(n)]
    Q = max(Q, max(demand))
    K = math.ceil(sum(demand) / Q) + 1
    return Instance(f"tiny-n{n}-s{seed}", coords, demand, Q, K=K, penalty=penalty)


# ---------- operators ----------
rng = random.Random(0)
for _ in range(2000):
    n = rng.randint(2, 30)
    p1 = rng.sample(range(1, n + 1), n)
    p2 = rng.sample(range(1, n + 1), n)
    c = order_crossover(p1, p2, rng)
    assert sorted(c) == list(range(1, n + 1))
    mutate(c, rng)
    assert sorted(c) == list(range(1, n + 1))
assert broken_pairs_distance([1, 2, 3], [1, 2, 3]) == 0
assert broken_pairs_distance([1, 2, 3], [3, 2, 1]) == 0       # reverse = same routes

# ---------- local search: gain must equal the real cost change ----------
for seed in range(200):
    rng = random.Random(seed)
    n = rng.randint(4, 25)
    Q = rng.choice([40, 60, 100])
    coords = [(500, 500)] + [(rng.randint(0, 1000), rng.randint(0, 1000)) for _ in range(n)]
    demand = [0] + [rng.randint(1, 30) for _ in range(n)]
    inst = Instance("ls", coords, demand, Q, penalty=150)
    tour = rng.sample(range(1, n + 1), n)
    k = rng.randint(1, n)
    routes = [tour[i::k] for i in range(k)]
    routes = [r for r in routes if r]
    lam = rng.choice([0.0, 1.0, 20.0])

    def pcost(rs):
        return evaluate(inst, rs) + lam * sum(max(0, sum(demand[c] for c in r) - Q) for r in rs)

    before = pcost(routes)
    gain = improve(routes, inst, lam, neighbour_lists(inst.dist, n, 8), rng)
    after = pcost(routes)
    assert gain >= -1e-9 and abs((before - after) - gain) < 1e-6, (seed, before, after, gain)
    assert sorted(c for r in routes for c in r) == list(range(1, n + 1))

# ---------- GA reaches the exact optimum on tiny instances ----------
print(f"{'instance':16s} {'opt':>7s}  plain-GA hits  memetic hits")
for n, seed in [(7, 1), (8, 2), (9, 3), (7, 11), (8, 12), (9, 13)]:
    inst = tiny_instance(n, seed)
    opt = exact_cvrp(inst)
    hits = {}
    for memetic in (False, True):
        h = 0
        for s in range(10):
            res = GeneticAlgorithm(inst, GAParams(time_limit=1.0, max_generations=100, pop_size=20, elite=5,
                                                  memetic=memetic), seed=s).run()
            assert check(inst, res.routes, reported_cost=res.cost) == (True, "OK")
            assert res.cost >= opt - 1e-6                  # never better than optimum
            h += abs(res.cost - opt) < 1e-6
        hits[memetic] = h
    print(f"{inst.name:16s} {opt:7.0f}  {hits[False]:>6d}/10      {hits[True]:>6d}/10")
    assert hits[True] >= 9 and hits[False] >= 9

print("GA tests passed ✅")
