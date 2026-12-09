"""
Task 6 (TS part): empirical validation of the asymptotic cost of Tabu Search.

Theory (see report, TS section):
    one candidate, delta evaluation       O(1)
    one candidate, full re-evaluation     O(n)
    candidates per iteration  C = O(n*G + sum_r m_r^2) = O(n*(G + L))
        (G = granular neighbours, m_r = customers in route r, L = max m_r)
    one TS iteration with delta           O(n*(G + L)) + O(L) to apply the move
    one TS iteration with full re-eval    O(C * n) = O(n^2 * (G + L))
With Q = 100 and demands U[1,30], L stays bounded (~10) and G = 15 is fixed,
so we expect log-log slopes ~1 (delta) and ~2 (full re-evaluation).

The full-re-evaluation iteration is not run (n = 800 would take minutes per
iteration); its time is C(n) x (measured time of one evaluate() call), which is
exactly what a TS without delta evaluation would spend on scoring.

    python3 -m experiments.ts_complexity --sizes 25 50 100 200 400 800

Outputs: results/ts_complexity.csv, results/ts_complexity_loglog.png
"""
import argparse
import csv
import math
import os
import random
import time

import numpy as np

from src.instance import Instance
from src.solution import evaluate
from src.ts.tabu import TSParams, TabuSearch, neighbourhood_size

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def make_instance(n, seed, Q):
    """Same generator as GA_kod/experiments/ga_complexity.py (comparable numbers)."""
    rng = random.Random(seed)
    coords = [(500, 500)] + [(rng.uniform(0, 1000), rng.uniform(0, 1000)) for _ in range(n)]
    demand = [0] + [rng.randint(1, 30) for _ in range(n)]
    K = math.ceil(sum(demand) / Q) + 1
    return Instance(f"rand{n}", coords, demand, Q, K=K, penalty=150, round_dist=True)


def measure(n, seed, iters, G):
    inst = make_instance(n, seed, 100)
    p = TSParams(time_limit=None, max_iters=iters, neighbours=G, restart_after=0)
    ts = TabuSearch(inst, p, seed=seed)
    res = ts.run()
    t_iter = res.time / res.iterations
    C = neighbourhood_size(ts)
    L = max(len(r) for r in ts.routes)
    sol = ts.solution()
    reps = 2000
    t0 = time.perf_counter()
    for _ in range(reps):
        evaluate(inst, sol)
    t_eval = (time.perf_counter() - t0) / reps
    return dict(n=n, seed=seed, G=G, L=L, candidates=C, ts_iteration_s=t_iter,
                delta_per_candidate_s=t_iter / C, full_eval_s=t_eval,
                full_iteration_est_s=C * t_eval)


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200, 400, 800])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--G", type=int, default=15)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    keys = ["candidates", "ts_iteration_s", "delta_per_candidate_s", "full_eval_s",
            "full_iteration_est_s", "L"]
    rows = []
    for n in args.sizes:
        runs = [measure(n, s, args.iters, args.G) for s in range(1, args.seeds + 1)]
        row = {"n": n, "G": args.G}
        for k in keys:
            row[k] = float(np.mean([r[k] for r in runs]))
        row["speedup"] = row["full_iteration_est_s"] / row["ts_iteration_s"]
        rows.append(row)
        print(f"n={n:4d}  C={row['candidates']:8.0f}  L={row['L']:4.1f}  "
              f"iter={row['ts_iteration_s'] * 1e3:8.2f} ms  "
              f"full-eval iter≈{row['full_iteration_est_s']:8.3f} s  "
              f"speed-up ×{row['speedup']:.0f}")

    ns = [r["n"] for r in rows]
    slopes = {k: round(slope(ns, [r[k] for r in rows]), 3)
              for k in ["candidates", "ts_iteration_s", "delta_per_candidate_s",
                        "full_eval_s", "full_iteration_est_s"]}
    print("slopes:", slopes)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ts_complexity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        f.write(f"# slopes: {slopes}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    series = [
        ("full_iteration_est_s", BLUE, "TS iteration, full re-evaluation of every candidate",
         "O(n²(G+L))"),
        ("ts_iteration_s", ORANGE, "TS iteration, O(1) delta evaluation", "O(n(G+L))"),
        ("full_eval_s", AQUA, "one full re-evaluation", "O(n)"),
        ("delta_per_candidate_s", YELLOW, "one candidate, delta evaluation", "O(1)"),
    ]
    for k, col, lab, th in series:
        ax.plot(ns, [r[k] for r in rows], color=col, lw=2, marker="o", ms=6,
                label=f"{lab}: slope {slopes[k]:.2f}  (theory {th})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of customers n (log scale)")
    ax.set_ylabel("time [s] (log scale)")
    ax.set_title("Tabu Search: measured time vs n", color=TEXT)
    ax.grid(color=GRID, lw=0.8, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "ts_complexity_loglog.png"), dpi=200)
    print(f"-> {args.out}/ts_complexity.csv, {args.out}/ts_complexity_loglog.png")


if __name__ == "__main__":
    main()
