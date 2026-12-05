# tests/test_cw.py
# Run from the repo root:  python3 -m tests.test_cw
from src.instance import Instance
from src.clarke_wright import savings_list, clarke_wright
from src.solution import check


def toy_instance():
    """3-customer example from our study session (distances set by hand)."""
    inst = Instance("toy3", coords=[(0, 0)] * 4, demand=[0, 3, 3, 3], Q=6)
    D = 10
    inst.dist = [
        [0, D, D, D],
        [D, 0, 4, 15],
        [D, 4, 0, 6],
        [D, 15, 6, 0],
    ]
    return inst


def test_savings():
    sav = savings_list(toy_instance())
    assert sav == [(16, 1, 2), (14, 2, 3), (5, 1, 3)], f"savings_list wrong: {sav}"


def test_toy_solution():
    inst = toy_instance()
    sol, cost = clarke_wright(inst)
    routes = sorted(sorted(r) for r in sol)
    assert routes == [[1, 2], [3]], f"routes wrong: {sol}"
    assert cost == 44, f"cost wrong: {cost}"
    ok, msg = check(inst, sol, cost)
    assert ok, msg


def test_benchmark_a32():
    from src.parser import parse
    inst = parse("instances/A-n32-k5.vrp")
    sol, cost = clarke_wright(inst)
    ok, msg = check(inst, sol, cost)
    assert ok, msg
    assert cost == 842, f"A-n32-k5 expected 842, got {cost}"


if __name__ == "__main__":
    test_savings();      print("savings_list  ✅")
    test_toy_solution(); print("toy solution  ✅")
    test_benchmark_a32(); print("A-n32-k5 842 ✅")
