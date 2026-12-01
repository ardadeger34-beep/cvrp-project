"""
GA parameter study (Task 7): mutation rate pm vs. solution quality (gap) and
population diversity.

    python -m experiments.ga_param_study instances/A-n45-k6.vrp \
        --rates 0 0.1 0.25 0.5 0.75 1.0 --seeds 10 --time 30 --variant both --workers 4

Outputs (in results/):
    ga_param_mutation_<instance>.csv   one row per (variant, pm, seed)
    ga_param_mutation_<instance>.png   left: gap (mean +- std) vs pm
                                       right: mean diversity vs pm
Diversity = mean broken-pairs distance between random pairs of giant tours
(0 = identical population, 1 = no shared adjacency), averaged over the run.
"""
import argparse
import csv
import os
import statistics as st
from concurrent.futures import ProcessPoolExecutor

from src.parser import parse
from src.solution import check, gap
from src.ga import GAParams, GeneticAlgorithm

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (dataviz palette)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def one_run(job):
    path, variant, pm, seed, t = job
    inst = parse(path)
    params = GAParams(pm=pm, time_limit=t, memetic=(variant == "memetic"),
                      track_diversity=True, diversity_every=5)
    r = GeneticAlgorithm(inst, params, seed=seed).run()
    ok, msg = check(inst, r.routes, reported_cost=r.cost)
    div = st.mean(d[1] for d in r.diversity) if r.diversity else float("nan")
    return dict(instance=inst.name, variant=variant, pm=pm, seed=seed, cost=r.cost,
                gap=gap(r.cost, inst.bks), feasible=ok, diversity=round(div, 4),
                generations=r.generations, time=round(r.time, 2),
                time_to_best=round(r.time_to_best, 2))


def plot(rows, name, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for variant, color in (("plain", BLUE), ("memetic", ORANGE)):
        rs = [r for r in rows if r["variant"] == variant]
        if not rs:
            continue
        pms = sorted({r["pm"] for r in rs})
        g = [[r["gap"] for r in rs if r["pm"] == p] for p in pms]
        dv = [[r["diversity"] for r in rs if r["pm"] == p] for p in pms]
        mean = [st.mean(x) for x in g]
        sd = [st.stdev(x) if len(x) > 1 else 0 for x in g]
        axes[0].errorbar(pms, mean, yerr=sd, color=color, lw=2, marker="o", ms=6,
                         capsize=4, label=f"{variant} GA")
        axes[1].plot(pms, [st.mean(x) for x in dv], color=color, lw=2, marker="o",
                     ms=6, label=f"{variant} GA")
    axes[0].set_ylabel("Gap to BKS (%)  (mean ± std)")
    axes[1].set_ylabel("Mean population diversity\n(broken-pairs distance)")
    for ax in axes:
        ax.set_xlabel("Mutation rate pm")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(TEXT2)
        ax.tick_params(colors=TEXT2)
        ax.legend(frameon=False, labelcolor=TEXT)
    fig.suptitle(f"GA mutation-rate study on {name}", color=TEXT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--rates", type=float, nargs="+", default=[0, 0.1, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--variant", choices=["plain", "memetic", "both"], default="both")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    variants = ["plain", "memetic"] if args.variant == "both" else [args.variant]
    jobs = [(args.instance, v, pm, s, args.time)
            for v in variants for pm in args.rates for s in range(1, args.seeds + 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(one_run, jobs))
    assert all(r["feasible"] for r in rows), "checker rejected a solution"

    os.makedirs(args.out, exist_ok=True)
    name = rows[0]["instance"]
    csv_path = os.path.join(args.out, f"ga_param_mutation_{name}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    png = os.path.join(args.out, f"ga_param_mutation_{name}.png")
    plot(rows, name, png)

    print(f"{'variant':8s} {'pm':>5s} {'mean gap%':>10s} {'std':>6s} {'diversity':>10s}")
    for v in variants:
        for pm in args.rates:
            rs = [r for r in rows if r["variant"] == v and r["pm"] == pm]
            g = [r["gap"] for r in rs]
            print(f"{v:8s} {pm:5.2f} {st.mean(g):10.2f} {st.stdev(g) if len(g) > 1 else 0:6.2f} "
                  f"{st.mean(r['diversity'] for r in rs):10.3f}")
    print(f"-> {csv_path}\n-> {png}")


if __name__ == "__main__":
    main()
