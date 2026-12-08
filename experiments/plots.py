# experiments/plots.py

import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.parser import parse
from src.generator import SIDE_X

# fixed colour per entity (never by rank) -- validated categorical palette, slots 1-2
COL = {"ga": "#257de0", "ts": "#f47230", "cw": "#666666"}
SAME_SIDE, CROSSING = "#257de0", "#f47230"
INK, GRID = "#191919", "#e6e6e6"
NAMES = {"cw": "Clarke–Wright", "ga": "Genetic Algorithm", "ts": "Tabu Search"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def side(x):
    return 0 if x < SIDE_X else 1


def crossing_edges(inst, route):
    """Edges of 0 -> route -> 0 whose ends are on different sides of the strait.
    Note: the depot (500, 500) lies on the line; by the rule x >= 500 it is on the
    Asian side, so every route that serves a European customer crosses at least twice."""
    path = [0] + list(route) + [0]
    return sum(side(inst.coords[a][0]) != side(inst.coords[b][0])
               for a, b in zip(path, path[1:]))


def bosphorus(ax):
    ax.axvline(SIDE_X, color="#00b894", lw=2, zorder=0)
    ax.text(SIDE_X + 8, 985, "Bosphorus", color=INK, fontsize=9, va="top")
    ax.text(250, 1015, "European side", ha="center", color=INK, fontsize=9)
    ax.text(750, 1015, "Asian side", ha="center", color=INK, fontsize=9)


def square(ax):
    ax.set_xlim(-20, 1020)
    ax.set_ylim(-20, 1040)
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.6)


def plot_instance(inst, out):
    fig, ax = plt.subplots(figsize=(6.2, 6.4))
    bosphorus(ax)
    pts = inst.coords[1:]
    for s, col, lab in [(0, SAME_SIDE, "customer (European)"), (1, CROSSING, "customer (Asian)")]:
        xs = [x for x, y in pts if side(x) == s]
        ys = [y for x, y in pts if side(x) == s]
        ax.scatter(xs, ys, s=22, color=col, edgecolor="white", lw=0.8, label=f"{lab}: {len(xs)}")
    ax.scatter(*inst.coords[0], marker="s", s=90, color=INK, label="depot (central lab)")
    square(ax)
    ax.set_title(f"{inst.name}: n={inst.n}, Q={inst.Q}, K={inst.K}, P={inst.penalty}",
                 loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_routes(inst, routes, cost, algo, out):
    fig, ax = plt.subplots(figsize=(6.2, 6.4))
    bosphorus(ax)
    n_cross = 0
    for r in routes:
        crosses = crossing_edges(inst, r) > 0
        n_cross += crosses
        path = [0] + list(r) + [0]
        xs = [inst.coords[i][0] for i in path]
        ys = [inst.coords[i][1] for i in path]
        ax.plot(xs, ys, color=CROSSING if crosses else SAME_SIDE, lw=1.4, alpha=0.9)
    cx = [x for x, _ in inst.coords[1:]]
    cy = [y for _, y in inst.coords[1:]]
    ax.scatter(cx, cy, s=14, color=INK, zorder=3, edgecolor="white", lw=0.6)
    ax.scatter(*inst.coords[0], marker="s", s=90, color=INK, zorder=4)
    ax.plot([], [], color=CROSSING, lw=2, label=f"crosses the strait: {n_cross}")
    ax.plot([], [], color=SAME_SIDE, lw=2, label=f"stays on one side: {len(routes) - n_cross}")
    square(ax)
    ax.set_title(f"{inst.name} - {NAMES.get(algo, algo)}: cost {cost}, {len(routes)} routes",
                 loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return n_cross


def read_conv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [float(r["time_s"]) for r in rows], [float(r["best_cost"]) for r in rows]


def plot_convergence(results, name, out):
    files = glob.glob(os.path.join(results, "convergence", f"{name}_*_s*.csv"))
    if not files:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.2))
    tmax = 1.0
    for algo in ("ga", "ts"):
        mine = sorted(f for f in files if f"_{algo}_s" in f)
        for k, f in enumerate(mine):
            t, c = read_conv(f)
            if not t:
                continue
            tmax = max(tmax, t[-1])
            ax.step(t, c, where="post", color=COL[algo], lw=1.2, alpha=0.55,
                    label=f"{NAMES[algo]} ({len(mine)} seeds)" if k == 0 else None)
    cw = [f for f in files if "_cw_s" in f]
    if cw:
        c = read_conv(cw[0])[1][-1]
        ax.axhline(c, color=COL["cw"], lw=1.5, ls="--", label=f"Clarke–Wright ({c:g})")
    inst_bks = None
    for p in glob.glob("instances/*.vrp"):
        if os.path.basename(p).startswith(name):
            inst_bks = parse(p).bks
    if inst_bks:
        ax.axhline(inst_bks, color=INK, lw=1, ls=":", label=f"BKS ({inst_bks})")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("best cost found")
    ax.set_title(f"Convergence on {name}", loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def plot_gaps(results, out):
    path = os.path.join(results, "raw_runs.csv")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["gap_%"] not in ("", "None")]
    insts = list(dict.fromkeys(r["instance"] for r in rows))
    algos = [a for a in ("ga", "ts") if any(r["algorithm"] == a for r in rows)]
    if not insts:
        return False
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    w = 0.32
    for j, algo in enumerate(algos):
        data = [[float(r["gap_%"]) for r in rows if r["instance"] == i and r["algorithm"] == algo
                 and r["feasible"] == "True"] for i in insts]
        pos = [k + (j - (len(algos) - 1) / 2) * w for k in range(len(insts))]
        keep = [(p, d) for p, d in zip(pos, data) if d]
        if keep:
            bp = ax.boxplot([d for _, d in keep], positions=[p for p, _ in keep], widths=w * 0.8,
                            patch_artist=True, medianprops={"color": INK})
            for b in bp["boxes"]:
                b.set_facecolor(COL[algo])
                b.set_alpha(0.75)
                b.set_edgecolor("white")
        ax.plot([], [], color=COL[algo], lw=8, alpha=0.75, label=NAMES[algo])
    cw = {r["instance"]: (float(r["gap_%"]), r["feasible"] == "True")
          for r in rows if r["algorithm"] == "cw"}
    for feas, lab in [(True, "Clarke–Wright"), (False, "Clarke–Wright, infeasible (> K routes)")]:
        xs = [k for k, i in enumerate(insts) if i in cw and cw[i][1] == feas]
        if xs:
            ax.scatter(xs, [cw[insts[k]][0] for k in xs], marker="D", s=36, zorder=3,
                       color=COL["cw"] if feas else "white", edgecolor=COL["cw"], lw=1.5, label=lab)
    ax.set_xticks(range(len(insts)))
    ax.set_xticklabels(insts)
    ax.set_ylabel("gap to BKS (%)")
    n_seeds = len({r["seed"] for r in rows if r["algorithm"] != "cw"})
    ax.set_title(f"Gap to best-known solution over {n_seeds} seeds", loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--convergence-instance", default="A-n45-k6")
    args = ap.parse_args()
    figs = os.path.join(args.results, "figures")
    os.makedirs(figs, exist_ok=True)

    medi = parse("instances/MediDrone-n100.vrp")
    plot_instance(medi, os.path.join(figs, "medidrone_instance.png"))
    print("-> medidrone_instance.png")

    best_path = os.path.join(args.results, "best_solutions.json")
    rows = []
    if os.path.exists(best_path):
        best = json.load(open(best_path))
        for key, sol in best.items():
            name, algo = key.split("|")
            if not name.startswith("MediDrone"):
                continue
            n_cross = plot_routes(medi, sol["routes"], sol["cost"], algo,
                                  os.path.join(figs, f"routes_{name}_{algo}.png"))
            edges = sum(crossing_edges(medi, r) for r in sol["routes"])
            rows.append({"instance": name, "algorithm": algo, "cost": sol["cost"],
                         "routes": len(sol["routes"]), "crossing_routes": n_cross,
                         "crossing_edges": edges})
            print(f"-> routes_{name}_{algo}.png  ({n_cross}/{len(sol['routes'])} routes cross)")
    if rows:
        with open(os.path.join(args.results, "crossings.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    for name in (args.convergence_instance, "MediDrone-n100"):
        if plot_convergence(args.results, name, os.path.join(figs, f"convergence_{name}.png")):
            print(f"-> convergence_{name}.png")
    if plot_gaps(args.results, os.path.join(figs, "gaps_boxplot.png")):
        print("-> gaps_boxplot.png")


if __name__ == "__main__":
    main()
