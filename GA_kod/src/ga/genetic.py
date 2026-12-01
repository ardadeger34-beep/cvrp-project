"""
Genetic Algorithm for CVRP: giant-tour representation + Split decoding
(Prins 2004), with an adaptive capacity penalty and an optional memetic
local search.

Fitness of an individual:  f = distance + lam * overload
    overload = 0 for every tour that admits a feasible split into <= K routes,
    so lam only matters on tight instances (Bin Packing part of CVRP).

One generation (generational replacement with elitism):
    1. sort population by fitness                         O(P log P)
    2. copy the E best individuals (elitism)
    3. until P individuals exist:
         p1, p2 <- k-tournament                           O(k)
         child  <- OX(p1, p2) with prob. pc               O(n)
         mutate(child) with prob. pm                      O(n)
         decode(child) = Split                            O(n L)  (O(K n L) if > K routes)
         [memetic] with prob. ls_prob: relocate/swap+2-opt O(n G + sum m_r^2) per round
         reject child if it is a clone (same distance and overload as an
         individual already in the new population)       O(1) hash lookup
    4. adapt lam from the fraction of feasible offspring  O(1)
    => one generation of the plain GA costs O(P * n * L) (Split dominates).

Diversity management:
    * duplicate rejection (Prins' "spacing" idea, O(1) per check);
    * random immigrants: after `stagnation` generations without improvement
      of the best feasible solution, the worst part of the population is
      replaced by new random individuals.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field, asdict

from src.solution import evaluate          # Person 1's full re-evaluation
from .split import decode, routes_to_tour
from .operators import tournament, order_crossover, mutate, broken_pairs_distance
from .local_search import improve, neighbour_lists


@dataclass
class GAParams:
    pop_size: int = 40
    pc: float = 0.9                 # crossover rate
    pm: float = 0.25                # mutation rate (prob. per offspring); tuned on A-n45-k6
    mutation: str = "mixed"         # swap | inversion | insertion | mixed
    tournament_k: int = 3
    elite: int = 10
    time_limit: float = 30.0        # seconds (wall clock)
    max_generations: int | None = None
    memetic: bool = False
    ls_prob: float = 0.3            # prob. of applying local search to an offspring
    neighbours: int = 10            # G, granular neighbourhood size for relocate
    dup_tries: int = 20             # attempts before a random immigrant is used
    stagnation: int = 300           # generations w/o improvement -> immigrants
    immigrant_frac: float = 0.5
    lam_init: float | None = None   # None -> max d(0,i) / 10
    lam_target: tuple = (0.2, 0.5)  # desired fraction of feasible offspring
    track_diversity: bool = False   # extra cost; used in the parameter study
    diversity_every: int = 10


@dataclass
class GAResult:
    cost: float
    routes: list
    tour: list
    feasible: bool
    seed: int
    generations: int
    evaluations: int
    duplicates_rejected: int
    immigrant_events: int
    time: float
    time_to_best: float
    final_lambda: float
    history: list = field(default_factory=list)     # (time, generation, best_cost)
    diversity: list = field(default_factory=list)   # (generation, mean BPD, feasible fraction)
    params: dict = field(default_factory=dict)


class _Ind:
    __slots__ = ("tour", "dist", "over", "routes")

    def __init__(self, tour, dist, over, routes):
        self.tour, self.dist, self.over, self.routes = tour, dist, over, routes

    @property
    def feasible(self):
        return self.over == 0

    def key(self):
        return (round(self.dist, 6), self.over)


class GeneticAlgorithm:
    def __init__(self, inst, params: GAParams | None = None, seed: int = 0,
                 initial_solutions=None):
        """inst: src.instance.Instance (Person 1) -- uses inst.dist, inst.demand,
        inst.Q, inst.K, inst.n.
        initial_solutions: optional list of route lists (e.g. Clarke-Wright)
        injected into the first population."""
        self.inst = inst
        self.p = params or GAParams()
        self.seed = seed
        self.rng = random.Random(seed)
        self.initial_solutions = initial_solutions or []
        self.customers = list(range(1, inst.n + 1))
        self.evaluations = 0
        self.lam = self.p.lam_init or max(inst.dist[0]) / 10.0
        self.lam_min, self.lam_max = self.lam / 100.0, self.lam * 100.0
        self.near = neighbour_lists(inst.dist, inst.n, self.p.neighbours) if self.p.memetic else None

    def fitness(self, ind):
        return ind.dist + self.lam * ind.over

    # -- evaluation -------------------------------------------------------------
    def _evaluate(self, tour, allow_ls=False):
        d, routes, over = decode(tour, self.inst, self.lam)
        self.evaluations += 1
        if allow_ls and self.p.memetic and self.rng.random() < self.p.ls_prob:
            if improve(routes, self.inst, self.lam, self.near, self.rng) > 1e-9:
                tour = routes_to_tour(routes)          # Lamarckian write-back
                d, routes, over = decode(tour, self.inst, self.lam)
                self.evaluations += 1
        return _Ind(tour, d, over, routes)

    def _random_ind(self):
        t = self.customers[:]
        self.rng.shuffle(t)
        return self._evaluate(t)

    # -- main loop --------------------------------------------------------------
    def run(self) -> GAResult:
        p, rng = self.p, self.rng
        t0 = time.perf_counter()
        deadline = t0 + p.time_limit if p.time_limit else math.inf

        pop, keys = [], set()
        for routes in self.initial_solutions:
            ind = self._evaluate(routes_to_tour(routes))
            if ind.key() not in keys:
                pop.append(ind); keys.add(ind.key())
        tries = 0
        while len(pop) < p.pop_size and tries < 50 * p.pop_size:
            ind = self._random_ind(); tries += 1
            if ind.key() not in keys:
                pop.append(ind); keys.add(ind.key())

        best = self._best_feasible(pop)
        time_to_best = time.perf_counter() - t0
        history = [(time_to_best, 0, best.dist if best else math.inf)]
        diversity = []
        gen = dup_rej = immig = stall = 0

        while time.perf_counter() < deadline and (p.max_generations is None or gen < p.max_generations):
            gen += 1
            pop.sort(key=self.fitness)
            fit = [self.fitness(x) for x in pop]
            new = pop[:p.elite]
            keys = {x.key() for x in new}
            n_off = n_feas = 0
            while len(new) < p.pop_size:
                if time.perf_counter() >= deadline:
                    break
                child = None
                for _ in range(p.dup_tries):
                    a = pop[tournament(fit, rng, p.tournament_k)]
                    b = pop[tournament(fit, rng, p.tournament_k)]
                    t = order_crossover(a.tour, b.tour, rng) if rng.random() < p.pc else a.tour[:]
                    if rng.random() < p.pm:
                        mutate(t, rng, p.mutation)
                    cand = self._evaluate(t, allow_ls=True)
                    n_off += 1
                    n_feas += cand.feasible
                    if cand.key() not in keys:
                        child = cand
                        break
                    dup_rej += 1
                if child is None:
                    child = self._random_ind()
                new.append(child)
                keys.add(child.key())
            if len(new) < p.pop_size:                  # time ran out mid-generation
                new.extend(pop[len(new):p.pop_size])
            pop = new

            # adaptive penalty: keep the feasible share of offspring in range
            if n_off:
                share = n_feas / n_off
                if share < p.lam_target[0]:
                    self.lam = min(self.lam * 1.2, self.lam_max)
                elif share > p.lam_target[1]:
                    self.lam = max(self.lam * 0.85, self.lam_min)

            cand = self._best_feasible(pop)
            if cand is not None and (best is None or cand.dist < best.dist - 1e-9):
                best = cand
                time_to_best = time.perf_counter() - t0
                history.append((time_to_best, gen, best.dist))
                stall = 0
            else:
                stall += 1

            if p.stagnation and stall >= p.stagnation:
                pop.sort(key=self.fitness)
                keep = pop[: max(p.elite, int(p.pop_size * (1 - p.immigrant_frac)))]
                keys = {x.key() for x in keep}
                guard = 0
                while len(keep) < p.pop_size and guard < 50 * p.pop_size:
                    ind = self._random_ind(); guard += 1
                    if ind.key() not in keys:
                        keep.append(ind); keys.add(ind.key())
                pop = keep
                immig += 1
                stall = 0

            if p.track_diversity and gen % p.diversity_every == 0:
                feas = sum(x.feasible for x in pop) / len(pop)
                diversity.append((gen, self._diversity(pop), feas))

        elapsed = time.perf_counter() - t0
        history.append((elapsed, gen, best.dist if best else math.inf))
        feasible = best is not None
        if best is None:                               # no feasible individual found
            best = min(pop, key=self.fitness)
        # independent full re-evaluation of the reported cost (Person 1's evaluate)
        assert abs(evaluate(self.inst, best.routes) - best.dist) < 1e-6
        return GAResult(
            cost=best.dist, routes=[r[:] for r in best.routes], tour=best.tour[:],
            feasible=feasible, seed=self.seed, generations=gen,
            evaluations=self.evaluations, duplicates_rejected=dup_rej,
            immigrant_events=immig, time=elapsed, time_to_best=time_to_best,
            final_lambda=self.lam, history=history, diversity=diversity,
            params=asdict(p))

    # -- helpers ----------------------------------------------------------------
    @staticmethod
    def _best_feasible(pop):
        feas = [x for x in pop if x.over == 0]
        return min(feas, key=lambda x: x.dist) if feas else None

    def _diversity(self, pop, pairs=60):
        """Mean broken-pairs distance over random pairs of individuals."""
        if len(pop) < 2:
            return 0.0
        s = 0.0
        for _ in range(pairs):
            a, b = self.rng.sample(range(len(pop)), 2)
            s += broken_pairs_distance(pop[a].tour, pop[b].tour)
        return s / pairs


def solve(inst, seed=0, time_limit=30.0, initial_solutions=None, **kw) -> GAResult:
    """Entry point for the experiment runner (Person 1):

        from src.ga import solve
        res = solve(inst, seed=s, time_limit=30, memetic=True,
                    initial_solutions=[cw_routes])      # optional CW seed
        res.cost, res.routes, res.history, res.time
    """
    params = GAParams(time_limit=time_limit, **kw)
    return GeneticAlgorithm(inst, params, seed, initial_solutions).run()
