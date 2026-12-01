"""
Task 6 (GA part): empirical validation of the asymptotic cost.

Theory (see docs/GA_report_section.md):
    Split                 O(n * L)   (L = max. customers per route)
                          O(n^2)     if L grows with n (capacity never binds)
    one plain generation  O(P * n * L)

Measured here on random instances (uniform coordinates in 1000x1000, demands
U[1,30], Q = 100, Bosphorus penalty 150):
    1. time per Split call, Q = 100        -> L is bounded (~ Q / mean demand),
                                              expected log-log slope ~ 1
    2. time per Split call, Q = infinity   -> L = n, expected slope ~ 2
    3. time per plain GA generation, Q=100:
         unlimited fleet (K=None)          -> O(P n L), expected slope ~ 1
         fleet bound K = ceil(sum q / Q)+1 -> random tours often need the
            K-limited Split, O(K n L) with K ~ n  -> expected slope ~ 2
    4. full re-evaluation of a solution    -> O(n), for comparison

    python -m experiments.ga_complexity --sizes 25 50 100 200 400 800

Outputs: results/ga_complexity.csv, results/ga_complexity_loglog.png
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
from src.ga import GAParams, GeneticAlgorithm
from src.ga.split import split, routes_from_pred, DECODE_STATS

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def make_instance(n, seed, Q):
    rng = random.Random(seed)
    coords = [(500, 500)] + [(rng.uniform(0, 1000), rng.uniform(0, 1000)) for _ in range(n)]
    demand = [0] + [rng.randint(1, 30) for _ in range(n)]
    K = math.ceil(sum(demand) / Q) + 1
    return Instance(f"rand{n}", coords, demand, Q, K=K, penalty=150, round_dist=True)


def time_split(inst, reps, rng):
    tours = []
    for _ in range(reps):
        t = list(range(1, inst.n + 1))
        rng.shuffle(t)
        tours.append(t)
    t0 = time.perf_counter()
    for t in tours:
        split(t, inst.dist, inst.demand, inst.Q)
    per_call = (time.perf_counter() - t0) / reps
    _, pred = split(tours[0], inst.dist, inst.demand, inst.Q)
    L = max(len(r) for r in routes_from_pred(tours[0], pred))
    # L_max = longest feasible segment that the inner loop scans
    return per_call, L


def time_eval(inst, reps, rng):
    t = list(range(1, inst.n + 1)); rng.shuffle(t)
    _, pred = split(t, inst.dist, inst.demand, inst.Q)
    routes = routes_from_pred(t, pred)
    t0 = time.perf_counter()
    for _ in range(reps):
        evaluate(inst, routes)
    return (time.perf_counter() - t0) / reps


def time_generation(inst, gens, seed):
    """Returns (seconds per generation, share of decodes that needed the
    K-limited or penalized Split)."""
    p = GAParams(pop_size=40, max_generations=gens, time_limit=None, stagnation=0)
    ga = GeneticAlgorithm(inst, p, seed=seed)
    for k in DECODE_STATS:
        DECODE_STATS[k] = 0
    t0 = time.perf_counter()
    r = ga.run()
    sec = (time.perf_counter() - t0) / (r.generations + 1)   # +1: initial population
    tot = sum(DECODE_STATS.values())
    return sec, (DECODE_STATS["limited"] + DECODE_STATS["penalized"]) / tot


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200, 400, 800])
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rows = []
    for n in args.sizes:
        inst = make_instance(n, args.seed, Q=100)
        big = make_instance(n, args.seed, Q=10 ** 9)          # capacity never binds
        reps = max(5, 20000 // n)
        s_q, L_q = time_split(inst, reps, rng)
        s_inf, L_inf = time_split(big, max(3, reps // n * 10 + 2), rng)
        ev = time_eval(inst, reps, rng)
        gen, kshare = time_generation(inst, args.gens, args.seed)
        nofleet = make_instance(n, args.seed, Q=100)
        nofleet.K = None                                   # unlimited fleet
        gen_nok, _ = time_generation(nofleet, args.gens, args.seed)
        rows.append(dict(n=n, split_Q100_s=s_q, L_Q100=L_q, split_Qinf_s=s_inf,
                         L_Qinf=L_inf, full_eval_s=ev, ga_generation_s=gen,
                         ga_generation_noK_s=gen_nok, share_K_split=round(kshare, 3)))
        print(f"n={n:4d}  split(Q=100)={s_q*1e3:8.3f} ms (L={L_q:2d})  "
              f"split(Q=inf)={s_inf*1e3:9.3f} ms (L={L_inf})  eval={ev*1e6:7.1f} us  "
              f"gen={gen*1e3:8.2f} ms (K-split {kshare:.0%})  gen(no K)={gen_nok*1e3:8.2f} ms",
              flush=True)

    ns = [r["n"] for r in rows]
    fits = {k: slope(ns, [r[k] for r in rows])
            for k in ("split_Q100_s", "split_Qinf_s", "ga_generation_s",
                      "ga_generation_noK_s", "full_eval_s")}
    print("log-log slopes:", {k: round(v, 2) for k, v in fits.items()})

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ga_complexity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
        f.write(f"# slopes: {fits}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    series = [("ga_generation_s", "GA generation, fleet bound K", BLUE, "O(P·K·n·L)"),
              ("ga_generation_noK_s", "GA generation, unlimited fleet", "#6a4ce2", "O(P·n·L)"),
              ("split_Qinf_s", "Split, Q=∞ (L = n)", ORANGE, "O(n²)"),
              ("split_Q100_s", "Split, Q=100 (L bounded)", AQUA, "O(n·L)"),
              ("full_eval_s", "Full re-evaluation", YELLOW, "O(n)")]
    for key, label, color, theory in series:
        ys = [r[key] for r in rows]
        ax.loglog(ns, ys, color=color, lw=2, marker="o", ms=6,
                  label=f"{label}: slope {fits[key]:.2f}  (theory {theory})")
    ax.set_xlabel("number of customers n (log scale)")
    ax.set_ylabel("time [s] (log scale)")
    ax.set_title("GA: measured time vs n", color=TEXT)
    ax.grid(True, which="both", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "ga_complexity_loglog.png"), dpi=200)
    print("-> results/ga_complexity.csv, results/ga_complexity_loglog.png")


if __name__ == "__main__":
    main()
