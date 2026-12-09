# tests/test_ts.py      run from the repo root:  python3 -m tests.test_ts
"""
Tabu Search tests (Person 3):
  * O(1) delta evaluation == full re-evaluation after EVERY applied move
    (all four move types, capacity-feasible and overloaded states)
  * start solution with > K routes (CW on A-n45-k6 has 7 > 6) is reduced to K
  * every result passes Person 1's checker, reported cost == evaluate()
  * TS reaches the exact optimum of the tiny instances (results/tiny_optima.csv)
  * same seed + iteration limit -> same result (reproducible)
"""
import csv

from src.instance import Instance
from src.parser import parse
from src.solution import evaluate, check
from src.clarke_wright import clarke_wright
from src.ts import tabu_search, reduce_to_k


def test_delta_equals_full_evaluation():
    for name in ["A-n32-k5", "A-n45-k6", "MediDrone-n100"]:
        inst = parse(f"instances/{name}.vrp")
        # small restart_after -> kicks create overloaded states as well
        r = tabu_search(inst, time_limit=None, max_iters=600, seed=3,
                        check_delta=True, restart_after=100, kick=8)
        assert all(r.moves[m] > 0 for m in ("relocate", "swap", "2opt", "2opt*")), r.moves
        assert r.restarts > 0


def test_reduce_to_k():
    inst = parse("instances/A-n45-k6.vrp")
    cw, _ = clarke_wright(inst)
    assert len(cw) == 7 > inst.K
    red = reduce_to_k(inst, cw, inst.K, lam=10.0)
    assert len(red) == inst.K
    assert sorted(c for r in red for c in r) == list(range(1, inst.n + 1))


def test_results_pass_checker():
    for name in ["A-n32-k5", "A-n45-k6", "A-n60-k9", "A-n80-k10", "MediDrone-n100"]:
        inst = parse(f"instances/{name}.vrp")
        r = tabu_search(inst, time_limit=2.0, seed=1)
        assert r.feasible, name
        assert check(inst, r.routes, r.cost) == (True, "OK"), name
        assert r.cost == evaluate(inst, r.routes)
        assert r.cost <= clarke_wright(inst)[1] or name == "A-n45-k6"   # never worse than CW start


def test_tiny_optima():
    with open("results/tiny_optima.csv") as f:
        opt = {row["instance"]: float(row["opt"]) for row in csv.DictReader(f)}
    for n in (7, 8, 9):
        inst = parse(f"instances/tiny/MediDrone-tiny-n{n}.vrp")
        r = tabu_search(inst, time_limit=1.0, seed=1)
        assert check(inst, r.routes, r.cost)[0]
        assert abs(r.cost - opt[inst.name]) < 1e-9, (inst.name, r.cost, opt[inst.name])


def test_toy():
    # same 3-customer example as test_cw: optimum [1,2] + [3] = 44
    inst = Instance("toy3", coords=[(0, 0)] * 4, demand=[0, 3, 3, 3], Q=6, K=2)
    inst.dist = [[0, 10, 10, 10], [10, 0, 4, 15], [10, 4, 0, 6], [10, 15, 6, 0]]
    r = tabu_search(inst, time_limit=None, max_iters=50, seed=1, check_delta=True)
    assert r.cost == 44 and sorted(sorted(x) for x in r.routes) == [[1, 2], [3]]


def test_float_distances():
    # unrounded (float) distances: running deltas must not drift from evaluate()
    from src.parser import parse as _parse
    base = _parse("instances/A-n32-k5.vrp")
    inst = Instance("A32-float", base.coords, base.demand, base.Q, K=base.K, round_dist=False)
    r = tabu_search(inst, time_limit=None, max_iters=3000, seed=2, check_delta=True)
    assert check(inst, r.routes, r.cost)[0] and abs(r.cost - evaluate(inst, r.routes)) < 1e-9


def test_reproducible():
    inst = parse("instances/A-n60-k9.vrp")
    a = tabu_search(inst, time_limit=None, max_iters=300, seed=7)
    b = tabu_search(inst, time_limit=None, max_iters=300, seed=7)
    assert a.cost == b.cost and a.routes == b.routes


if __name__ == "__main__":
    test_delta_equals_full_evaluation(); print("delta == full evaluation   ✅")
    test_reduce_to_k();                  print("CW 7 routes -> K = 6       ✅")
    test_results_pass_checker();         print("checker OK on 5 instances  ✅")
    test_tiny_optima();                  print("tiny optima n = 7, 8, 9    ✅")
    test_toy();                          print("toy optimum 44             ✅")
    test_float_distances();              print("float distances, no drift  ✅")
    test_reproducible();                 print("reproducible (same seed)   ✅")
