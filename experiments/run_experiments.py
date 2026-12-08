# experiments/run_experiments.py

import argparse
import csv
import glob
import json
import os
import platform
import statistics
import time

from src.parser import parse
from src.solution import check, gap
from src.clarke_wright import clarke_wright

BENCHMARKS = ["instances/A-n32-k5.vrp", "instances/A-n45-k6.vrp",
              "instances/A-n60-k9.vrp", "instances/A-n80-k10.vrp",
              "instances/MediDrone-n100.vrp"]
TINY = sorted(glob.glob("instances/tiny/*.vrp"))


def budget_for(n, scale=1.0):
    """Equal wall-clock budget for GA and TS (Task 7)."""
    return (30.0 if n <= 50 else 60.0) * scale


# ---------------------------------------------------------------- algorithms
# every adapter returns a dict: routes, cost, time, time_to_best, history[(t, best)]

def run_cw(inst, budget, seed, args):
    t0 = time.perf_counter()
    routes, cost = clarke_wright(inst)
    t = time.perf_counter() - t0
    return {"routes": routes, "cost": cost, "time": t, "time_to_best": t,
            "history": [(t, cost)]}


def run_ga(inst, budget, seed, args):
    from src.ga import GAParams, GeneticAlgorithm
    params = GAParams(time_limit=budget, memetic=args.ga_memetic)
    init = [clarke_wright(inst)[0]] if args.ga_cw_seed else None
    res = GeneticAlgorithm(inst, params, seed=seed, initial_solutions=init).run()
    hist = [(t, c) for (t, _gen, c) in res.history]
    return {"routes": res.routes, "cost": res.cost, "time": res.time,
            "time_to_best": res.time_to_best, "history": hist}


def run_ts(inst, budget, seed, args):
    from src.ts import tabu_search                       # Person 3
    init = clarke_wright(inst)[0]                        # Task 5: start from CW
    t0 = time.perf_counter()
    res = tabu_search(inst, time_limit=budget, seed=seed, initial_routes=init)
    t = time.perf_counter() - t0
    get = (lambda k, d=None: res.get(k, d)) if isinstance(res, dict) \
        else (lambda k, d=None: getattr(res, k, d))
    hist = list(get("history", []) or [])
    return {"routes": get("routes"), "cost": get("cost"), "time": get("time", t),
            "time_to_best": get("time_to_best", hist[-1][0] if hist else t),
            "history": [(h[0], h[-1]) for h in hist]}


ALGOS = {"cw": run_cw, "ga": run_ga, "ts": run_ts}
DETERMINISTIC = {"cw"}                                   # run once, not 10 times


def available(name):
    """TS may not exist yet -> skip it with a message instead of crashing."""
    if name == "ts":
        try:
            import src.ts  # noqa: F401
        except ImportError:
            print("!! src/ts not found -> skipping Tabu Search (Person 3)")
            return False
    return True


# ---------------------------------------------------------------- helpers

def write_hardware(path):
    lines = [f"platform : {platform.platform()}",
             f"machine  : {platform.machine()}",
             f"processor: {platform.processor() or 'n/a'}",
             f"cpu count: {os.cpu_count()}",
             f"python   : {platform.python_version()}"]
    try:                                                 # macOS: real CPU name
        import subprocess
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True).stdout.strip()
        if cpu:
            lines.append(f"cpu      : {cpu}")
    except Exception:
        pass
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def load_optima(path="results/tiny_optima.csv"):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["instance"]: float(r["opt"]) for r in csv.DictReader(f)}


def summarize(rows, optima):
    groups = {}
    for r in rows:
        groups.setdefault((r["instance"], r["algorithm"]), []).append(r)
    out = []
    for (name, algo), rs in groups.items():
        costs = [r["cost"] for r in rs if r["feasible"]]
        row = {"instance": name, "n": rs[0]["n"], "algorithm": algo,
               "runs": len(rs), "feasible_runs": len(costs),
               "best_any": min(r["cost"] for r in rs),      # incl. infeasible (e.g. CW > K routes)
               "best": min(costs) if costs else None,
               "mean": round(statistics.mean(costs), 2) if costs else None,
               "std": round(statistics.stdev(costs), 2) if len(costs) > 1 else 0.0,
               "mean_time_s": round(statistics.mean(r["time_s"] for r in rs), 3),
               "mean_time_to_best_s": round(statistics.mean(r["time_to_best_s"] for r in rs), 3),
               "bks": rs[0]["bks"]}
        b = rs[0]["bks"]
        row["best_gap_%"] = round(gap(row["best"], b), 2) if costs and b else None
        row["mean_gap_%"] = round(gap(row["mean"], b), 2) if costs and b else None
        if name in optima:
            opt = optima[name]
            row["opt"] = opt
            row["hits_opt"] = sum(abs(c - opt) < 1e-6 for c in costs)
        out.append(row)
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", default=None)
    ap.add_argument("--tiny", action="store_true", help="run on instances/tiny/*.vrp")
    ap.add_argument("--algos", nargs="+", default=["cw", "ga", "ts"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=1, help="seeds = base .. base+seeds-1")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the time budget")
    ap.add_argument("--budget", type=float, default=None, help="fixed budget in s (overrides rule)")
    ap.add_argument("--ga-plain", dest="ga_memetic", action="store_false",
                    help="plain GA without local search (default: memetic GA, Person 2's best variant)")
    ap.add_argument("--ga-cw-seed", action="store_true", help="inject CW into GA population")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    paths = args.instances or (TINY if args.tiny else BENCHMARKS)
    if args.tiny and args.budget is None:
        args.budget = 5.0                  # tiny cases: 5 s per run is plenty
    tag = "tiny_" if args.tiny else ""
    algos = [a for a in args.algos if a in ALGOS and available(a)]
    seeds = list(range(args.seed_base, args.seed_base + args.seeds))
    os.makedirs(os.path.join(args.out, "convergence"), exist_ok=True)
    write_hardware(os.path.join(args.out, "hardware.txt"))
    optima = load_optima(os.path.join(args.out, "tiny_optima.csv"))

    insts = [parse(p) for p in paths]
    est = sum((args.budget or budget_for(i.n, args.scale)) * len(seeds)
              for i in insts for a in algos if a not in DETERMINISTIC)
    print(f"instances={len(insts)} algos={algos} seeds={seeds}  "
          f"estimated time ~ {est / 60:.1f} min")

    rows, best = [], {}
    raw_path = os.path.join(args.out, f"{tag}raw_runs.csv")
    for inst in insts:
        budget = args.budget or budget_for(inst.n, args.scale)
        for algo in algos:
            for seed in ([seeds[0]] if algo in DETERMINISTIC else seeds):
                res = ALGOS[algo](inst, budget, seed, args)
                ok, msg = check(inst, res["routes"], res["cost"])   # independent referee
                g = gap(res["cost"], inst.bks)
                row = {"instance": inst.name, "n": inst.n, "algorithm": algo,
                       "seed": seed, "budget_s": budget, "cost": res["cost"],
                       "bks": inst.bks, "gap_%": None if g is None else round(g, 2),
                       "routes": len(res["routes"]), "K": inst.K,
                       "feasible": ok, "check": msg,
                       "time_s": round(res["time"], 3),
                       "time_to_best_s": round(res["time_to_best"], 3)}
                rows.append(row)
                write_csv(raw_path, rows)                # save after every run
                with open(os.path.join(args.out, "convergence",
                                       f"{inst.name}_{algo}_s{seed}.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["time_s", "best_cost"])
                    w.writerows(res["history"])
                key = f"{inst.name}|{algo}"
                if ok and (key not in best or res["cost"] < best[key]["cost"]):
                    best[key] = {"cost": res["cost"], "seed": seed, "routes": res["routes"]}
                print(f"{inst.name:18s} {algo:3s} seed={seed:2d} cost={res['cost']:>9} "
                      f"gap={row['gap_%']}  routes={len(res['routes'])}/{inst.K}  {msg}")

    summary = summarize(rows, optima)
    write_csv(os.path.join(args.out, f"{tag}summary.csv"), summary)
    with open(os.path.join(args.out, f"{tag}best_solutions.json"), "w") as f:
        json.dump(best, f, indent=1)
    print(f"\n-> {raw_path}\n-> {args.out}/{tag}summary.csv")
    for s in summary:
        extra = f"  hits={s['hits_opt']}/{s['feasible_runs']}" if "hits_opt" in s else ""
        print(f"{s['instance']:18s} {s['algorithm']:3s} best={s['best']} mean={s['mean']} "
              f"std={s['std']} gap={s['best_gap_%']}/{s['mean_gap_%']}{extra}")


if __name__ == "__main__":
    main()
