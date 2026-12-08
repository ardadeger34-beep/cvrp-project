# tests/test_tiny_exact.py
# Run from the repo root:  python3 -m tests.test_tiny_exact
import itertools

from src.instance import Instance
from src.parser import parse
from src.tiny_exact import partitions, solve_exact
from src.ga.split import split_limited, INF


def test_bell_numbers():
    # number of partitions must follow the Bell recurrence: 1, 1, 2, 5, 15, 52, 203, 877
    counts = [sum(1 for _ in partitions(list(range(n)))) for n in range(8)]
    assert counts == [1, 1, 2, 5, 15, 52, 203, 877], counts


def test_toy():
    # same 3-customer example as test_cw: optimum is [1,2] + [3] = 44
    inst = Instance("toy3", coords=[(0, 0)] * 4, demand=[0, 3, 3, 3], Q=6)
    inst.dist = [[0, 10, 10, 10], [10, 0, 4, 15], [10, 4, 0, 6], [10, 15, 6, 0]]
    cost, routes, _ = solve_exact(inst)
    assert cost == 44 and sorted(sorted(r) for r in routes) == [[1, 2], [3]]


def test_against_giant_tour_bruteforce():
    # independent second method: every giant tour (n! permutations) + Person 2's
    # optimal K-limited Split. Both methods must give the same optimum.
    inst = parse("instances/tiny/MediDrone-tiny-n7.vrp")
    opt, _, _ = solve_exact(inst)
    best = INF
    for perm in itertools.permutations(range(1, inst.n + 1)):
        c, _, _ = split_limited(list(perm), inst.dist, inst.demand, inst.Q, inst.K)
        best = min(best, c)
    assert abs(best - opt) < 1e-9, (best, opt)


if __name__ == "__main__":
    test_bell_numbers();                 print("Bell numbers (recurrence)  ✅")
    test_toy();                          print("toy optimum 44             ✅")
    test_against_giant_tour_bruteforce(); print("n=7 matches 2nd method     ✅")
