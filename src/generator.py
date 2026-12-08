# src/generator.py

import math
import os

import numpy as np

from src.instance import Instance

TEAM_ID_LAST4 = [6055, 3949, 6386, 2562]
SEED = sum(TEAM_ID_LAST4)            # 18952
SIDE_X = 500                         # Bosphorus line
PENALTY = 150
Q = 100


def generate(n=100, seed=SEED, n_clusters=5, eu_clusters=2, random_frac=0.2,
             sigma=60.0, Q=Q, penalty=PENALTY, qmin=1, qmax=30, name=None):
   
    rng = np.random.default_rng(seed)

    n_random = round(random_frac * n)          # ~20 % uniform customers
    n_clustered = n - n_random

    # --- cluster centres: eu_clusters on the left, the rest on the right ---
    centres = []
    for c in range(n_clusters):
        if c < eu_clusters:                    # European side
            cx = rng.uniform(100, SIDE_X - 100)
        else:                                  # Asian side
            cx = rng.uniform(SIDE_X + 100, 900)
        cy = rng.uniform(100, 900)
        centres.append((cx, cy))

    # --- split the clustered customers as evenly as possible ---------------
    sizes = [n_clustered // n_clusters] * n_clusters
    for c in range(n_clustered % n_clusters):
        sizes[c] += 1

    pts = []
    for (cx, cy), size in zip(centres, sizes):
        xy = rng.normal(loc=(cx, cy), scale=sigma, size=(size, 2))
        pts.extend(map(tuple, xy))
    pts.extend(map(tuple, rng.uniform(0, 1000, size=(n_random, 2))))

    # integer coordinates inside the square
    pts = [(int(np.clip(round(x), 0, 1000)), int(np.clip(round(y), 0, 1000)))
           for x, y in pts]

    # shuffle so customer ids do not reveal the cluster structure
    order = rng.permutation(n)
    pts = [pts[i] for i in order]

    demand = [0] + [int(q) for q in rng.integers(qmin, qmax + 1, size=n)]
    K = math.ceil(sum(demand) / Q) + 1

    coords = [(SIDE_X, 500)] + pts            # index 0 = depot (500, 500)
    name = name or f"MediDrone-n{n}"
    return Instance(name, coords, demand, Q, K=K, penalty=penalty, round_dist=True)


def generate_tiny(n, seed=None):
    return generate(n=n, seed=SEED + n if seed is None else seed, n_clusters=2,
                    eu_clusters=1, name=f"MediDrone-tiny-n{n}")


def write_vrp(inst, path, comment=""):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"NAME : {inst.name}\n")
        f.write(f"COMMENT : {comment}\n")
        f.write("TYPE : CVRP\n")
        f.write(f"DIMENSION : {inst.n + 1}\n")
        f.write("EDGE_WEIGHT_TYPE : EUC_2D\n")
        f.write(f"CAPACITY : {inst.Q}\n")
        f.write(f"TRUCKS : {inst.K}\n")
        f.write(f"BOSPHORUS_PENALTY : {inst.penalty}\n")
        f.write("NODE_COORD_SECTION\n")
        for i, (x, y) in enumerate(inst.coords, start=1):     # file ids start at 1
            f.write(f" {i} {x} {y}\n")
        f.write("DEMAND_SECTION\n")
        for i, q in enumerate(inst.demand, start=1):
            f.write(f"{i} {q}\n")
        f.write("DEPOT_SECTION\n 1\n -1\nEOF\n")


def describe(inst):
    """Short summary used in the report / README."""
    eu = sum(1 for x, _ in inst.coords[1:] if x < SIDE_X)
    return (f"{inst.name}: n={inst.n}, Q={inst.Q}, K={inst.K}, "
            f"sum q={sum(inst.demand)}, European={eu}, Asian={inst.n - eu}, "
            f"P={inst.penalty}")


if __name__ == "__main__":
    note = f"seed {SEED} = " + " + ".join(map(str, TEAM_ID_LAST4))
    main = generate()
    write_vrp(main, "instances/MediDrone-n100.vrp", note)
    print(describe(main))
    for n in (7, 8, 9):
        t = generate_tiny(n)
        write_vrp(t, f"instances/tiny/MediDrone-tiny-n{n}.vrp", f"seed {SEED + n}")
        print(describe(t))
