# tests/test_generator.py
# Run from the repo root:  python3 -m tests.test_generator
import math

from src.generator import generate, generate_tiny, write_vrp, SEED
from src.parser import parse


def test_seed():
    assert SEED == 6055 + 3949 + 6386 + 2562 == 18952


def test_rules():
    inst = generate()
    assert inst.n == 100 and inst.Q == 100 and inst.penalty == 150
    assert inst.coords[0] == (500, 500)                          # depot at centre
    assert all(0 <= x <= 1000 and 0 <= y <= 1000 for x, y in inst.coords)
    assert inst.demand[0] == 0 and all(1 <= q <= 30 for q in inst.demand[1:])
    assert inst.K == math.ceil(sum(inst.demand) / inst.Q) + 1
    eu = sum(1 for x, _ in inst.coords[1:] if x < 500)
    assert 0 < eu < 100                                          # both sides used


def test_reproducible():
    assert generate().coords == generate().coords                # same seed -> same data
    assert generate(seed=1).coords != generate().coords          # other seed -> other data


def test_roundtrip(tmp="/tmp/medidrone_test.vrp"):
    inst = generate_tiny(8)
    write_vrp(inst, tmp)
    back = parse(tmp)
    assert back.coords == inst.coords and back.demand == inst.demand
    assert back.K == inst.K and back.penalty == inst.penalty and back.dist == inst.dist


if __name__ == "__main__":
    test_seed();         print("seed 18952        ✅")
    test_rules();        print("Task 2b rules     ✅")
    test_reproducible(); print("reproducible      ✅")
    test_roundtrip();    print("write/parse loop  ✅")
