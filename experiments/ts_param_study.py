"""
TS parameter study (Task 7): tabu tenure vs. solution quality (gap) and
search diversity.

    python3 -m experiments.ts_param_study instances/A-n80-k10.vrp \
        --tenures 0 3 7 15 30 60 120 --seeds 10 --time 10 --workers 2

Outputs (in results/):
    ts_param_tenure_<instance>.csv   one row per (tenure, seed)
    ts_param_tenure_<instance>.png   left : gap (mean +- std) vs tenure
                                     right: share of distinct states among the
                                            visited states (1 = never revisits,
                                            low = the search cycles)
tenure = 0 is a plain "best admissible neighbour" walk without memory:
it cycles between a few local optima.
"""
import argparse
import csv
import os
import statistics as st
from concurrent.futures import ProcessPoolExecutor

from src.parser import parse
from src.solution import check, gap
from src.clarke_wright import clarke_wright
from src.ts import tabu_search

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def one_run(job):
    path, tenure, seed, t = job
    inst = parse(path)
    r = tabu_search(inst, time_limit=t, seed=seed, initial_routes=clarke_wright(inst)[0],
                    tenure=tenure)
    ok, _ = check(inst, r.routes, reported_cost=r.cost)
    return dict(instance=inst.name, tenure=tenure, seed=seed, cost=r.cost,
                gap=gap(r.cost, inst.bks), feasible=ok, iterations=r.iterations,
                distinct_share=round(r.distinct_visited / max(r.iterations, 1), 4),
                restarts=r.restarts, aspirations=r.aspirations,
                time=round(r.time, 2), time_to_best=round(r.time_to_best, 2))


def plot(rows, name, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = sorted({r["tenure"] for r in rows})
    xs = list(range(len(ts)))                      # categorical x (tenures are not linear)
    g = [[r["gap"] for r in rows if r["tenure"] == t] for t in ts]
    dv = [[r["distinct_share"] for r in rows if r["tenure"] == t] for t in ts]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].errorbar(xs, [st.mean(x) for x in g],
                     yerr=[st.stdev(x) if len(x) > 1 else 0 for x in g],
                     color=ORANGE, lw=2, marker="o", ms=6, capsize=4, label="Tabu Search")
    axes[0].set_ylabel("Gap to BKS (%)  (mean ± std)")
    axes[1].plot(xs, [st.mean(x) for x in dv], color=ORANGE, lw=2, marker="o", ms=6,
                 label="Tabu Search")
    axes[1].set_ylabel("Distinct states / iterations\n(1 = no revisits)")
    for ax in axes:
        ax.set_xticks(xs, [str(t) for t in ts])
        ax.set_xlabel("Tabu tenure θ (iterations)")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT2)
        ax.legend(frameon=False)
    fig.suptitle(f"TS tenure study on {name}", color=TEXT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--tenures", type=int, nargs="+", default=[0, 3, 7, 15, 30, 60, 120])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    jobs = [(args.instance, t, s, args.time) for t in args.tenures
            for s in range(1, args.seeds + 1)]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(one_run, jobs))
    name = rows[0]["instance"]
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, f"ts_param_tenure_{name}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, name, os.path.join(args.out, f"ts_param_tenure_{name}.png"))
    for t in args.tenures:
        rs = [r for r in rows if r["tenure"] == t]
        gs = [r["gap"] for r in rs]
        print(f"tenure={t:4d}  gap mean={st.mean(gs):.2f}%  std={st.stdev(gs):.2f}  "
              f"best={min(gs):.2f}%  distinct={st.mean(r['distinct_share'] for r in rs):.3f}  "
              f"feasible={sum(r['feasible'] for r in rs)}/{len(rs)}")
    print(f"-> {csv_path}")


if __name__ == "__main__":
    main()
