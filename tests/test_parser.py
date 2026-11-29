# tests/test_parser.py      run:  python -m tests.test_parser
from src.parser import parse
from src.solution import evaluate, check

EXPECTED = {
    #  name        n   Q    K   BKS
    "A-n32-k5":  (31, 100, 5, 784),
    "A-n45-k6":  (44, 100, 6, 944),
    "A-n60-k9":  (59, 100, 9, 1354),
    "A-n80-k10": (79, 100, 10, 1763),
}

for name, (n, Q, K, bks) in EXPECTED.items():
    inst = parse(f"instances/{name}.vrp")
    assert inst.n == n, (name, inst.n)
    assert inst.Q == Q, (name, inst.Q)
    assert inst.K == K, (name, inst.K)
    assert inst.bks == bks, (name, inst.bks)
    assert inst.demand[0] == 0                       # depot is index 0
    assert len(inst.dist) == n + 1                   # (n+1) x (n+1) matrix
    assert sum(inst.demand) <= K * Q                 # instance is feasible with K vehicles

# A-n32-k5: depot is node 1 in the file -> index 0 in our instance
inst = parse("instances/A-n32-k5.vrp")
assert inst.coords[0] == (82, 76)                    # file: " 1 82 76"
assert inst.coords[1] == (96, 44)                    # file: " 2 96 44"
assert inst.demand[1] == 19                          # file: "2 19"

# The "784 test": the optimal A-n32-k5 solution (CVRPLIB format: depot = 0,
# customers 1..n). If parser + rounding + evaluate are correct, its cost is
# exactly the BKS 784.
OPTIMAL_A_N32_K5 = [
    [21, 31, 19, 17, 13, 7, 26],
    [12, 1, 16, 30],
    [27, 24],
    [29, 18, 8, 9, 22, 15, 10, 25, 5, 20],
    [14, 28, 11, 4, 23, 3, 2, 6],
]
assert evaluate(inst, OPTIMAL_A_N32_K5) == 784
assert check(inst, OPTIMAL_A_N32_K5, reported_cost=784) == (True, "OK")

print("All parser tests passed ✅")
