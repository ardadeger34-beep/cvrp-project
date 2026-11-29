# tests/test_basic.py      run:  python -m tests.test_basic
from src.instance import Instance
from src.solution import evaluate, check, gap

# ---------- Instance tests ----------
a = Instance("t1", [(0, 0), (3, 4)], [0, 10], Q=100)
assert a.dist[0][1] == 5 and a.dist[1][0] == 5 and a.dist[0][0] == 0

b = Instance("t2", [(400, 0), (600, 0)], [0, 10], Q=100, penalty=150)
assert b.dist[0][1] == 350                     # Bosphorus crossing: 200 + 150

c = Instance("t3", [(400, 0), (450, 0)], [0, 10], Q=100, penalty=150)
assert c.dist[0][1] == 50                      # same side, no penalty

d = Instance("t4", [(499, 0), (500, 0)], [0, 10], Q=100, penalty=150)
assert d.dist[0][1] == 151                     # x = 500 belongs to the Asian side

# ---------- Toy instance ----------
#   3 (0,4) ---- 2 (3,4)
#     |            |
#   0 (0,0) ---- 1 (3,0) ---- 4 (6,0)
coords = [(0, 0), (3, 0), (3, 4), (0, 4), (6, 0)]
demand = [0, 40, 30, 50, 60]
toy = Instance("toy", coords, demand, Q=100, K=3)

# evaluate: [1,2,3] = 3+4+3+4 = 14 ,  [4] = 6+6 = 12  -> 26
assert evaluate(toy, [[1, 2, 3], [4]]) == 26

# feasible solution: [1,2]=3+4+5=12 , [3]=4+4=8 , [4]=12  -> 32 ; loads 70, 50, 60
good = [[1, 2], [3], [4]]
assert evaluate(toy, good) == 32
assert check(toy, good, reported_cost=32) == (True, "OK")

# violations that check() must catch
assert not check(toy, [[1, 2, 3], [4]])[0]             # load 120 > 100
assert not check(toy, [[1, 2], [4]])[0]                # customer 3 missing
assert not check(toy, [[1, 2], [2, 3], [4]])[0]        # customer 2 visited twice
assert not check(toy, [[1, 2], [3], [4], []])[0]       # empty route
assert not check(toy, [[1, 2], [3], [5]])[0]           # invalid id
assert not check(toy, [[1], [2], [3], [4]])[0]         # 4 rota > K = 3
assert not check(toy, good, reported_cost=30)[0]       # wrong reported cost

# Gap
assert abs(gap(800, 784) - 2.0408) < 1e-3
assert gap(800, None) is None

print("All tests passed ✅")
