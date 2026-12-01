"""
Run the GA on one instance and validate the result with Person 1's checker.

    python -m src.ga.run_ga instances/A-n32-k5.vrp --time 30 --seed 1
    python -m src.ga.run_ga instances/A-n45-k6.vrp --time 30 --seed 1 --memetic
"""
import argparse

from src.parser import parse
from src.solution import check, gap
from src.ga import GAParams, GeneticAlgorithm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--pc", type=float, default=0.9)
    ap.add_argument("--pm", type=float, default=0.25)
    ap.add_argument("--mutation", default="mixed",
                    choices=["mixed", "swap", "inversion", "insertion"])
    ap.add_argument("--memetic", action="store_true")
    args = ap.parse_args()

    inst = parse(args.instance)
    params = GAParams(pop_size=args.pop, pc=args.pc, pm=args.pm,
                      mutation=args.mutation, time_limit=args.time,
                      memetic=args.memetic)
    res = GeneticAlgorithm(inst, params, seed=args.seed).run()

    ok, msg = check(inst, res.routes, reported_cost=res.cost)
    g = gap(res.cost, inst.bks)
    print(f"{inst.name}  cost={res.cost}  BKS={inst.bks}  "
          f"gap={'-' if g is None else f'{g:.2f}%'}  routes={len(res.routes)}  "
          f"gens={res.generations}  time={res.time:.1f}s  "
          f"time_to_best={res.time_to_best:.1f}s  check={msg}")
    for k, r in enumerate(res.routes, 1):
        print(f"Route #{k}: {' '.join(map(str, r))}")


if __name__ == "__main__":
    main()
