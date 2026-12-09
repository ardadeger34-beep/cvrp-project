"""
Tabu Search for CVRP -- Person 3.

Uses Person 1's data layer (src.instance.Instance, src.solution.evaluate/check)
and Person 1's Clarke-Wright solution as the starting point (Task 5).

Solution representation
    K route slots (a slot may be empty); every customer is in exactly one slot.
    The fleet bound K is kept as a HARD constraint (never more than K routes),
    the capacity Q as a SOFT constraint:

        f(S) = dist(S) + lam * overload(S),   overload(S) = sum_r max(0, L_r - Q)

    lam is adapted during the search (Gendreau, Hertz & Laporte 1994):
    too many infeasible iterations -> lam grows, too many feasible -> lam shrinks.
    Only capacity-feasible solutions can become the reported best.

Neighbourhood (all moves with O(1) delta evaluation)
    p, s     = predecessor / successor of u   (0 = depot)
    pv, sv   = predecessor / successor of v
    ov(L)    = max(0, L - Q)

    * Relocate u (route A) next to v (route B, or the same route):
        d_dist = d(p,s) - d(p,u) - d(u,s) + d(x,u) + d(u,y) - d(x,y)
        (x,y) = (pv,v) "insert before v"  or  (v,sv) "insert after v"
        d_over = ov(L_A - q_u) - ov(L_A) + ov(L_B + q_u) - ov(L_B)
      plus "relocate u into an empty slot" (opens a new route, only if < K used).
    * Swap u (route A) and v (route B):
        d_dist = d(p,v) + d(v,s) - d(p,u) - d(u,s)
               + d(pv,u) + d(u,sv) - d(pv,v) - d(v,sv)
        d_over = ov(L_A - q_u + q_v) - ov(L_A) + ov(L_B - q_v + q_u) - ov(L_B)
    * 2-opt (intra-route): remove (a,b),(c,e), add (a,c),(b,e), reverse b..c
        d_dist = d(a,c) + d(b,e) - d(a,b) - d(c,e),  d_over = 0
    * 2-opt* (inter-route tail exchange), two orientations
        A' = A[..u] + B[v..],  B' = B[..pv] + A[s..]     adds arc (u,v)
        A' = A[..p] + B[sv..], B' = B[..v]  + A[u..]     adds arc (v,u)
      new loads from prefix loads in O(1).

    Granular neighbourhood: v ranges over the G nearest customers of u
    (Toth & Vigo 2003), so one iteration evaluates O(n*G) inter-route moves
    plus O(sum_r m_r^2) intra-route 2-opt moves.

Tabu list (arc based)
    Every arc removed by the applied move is tabu for `tenure + U{0..tenure/2}`
    iterations: a move that would re-create a tabu arc is forbidden. This blocks
    the reverse of every move type with one rule (relocate back, swap back,
    undo a 2-opt).
    Aspiration: a tabu move is allowed if it gives a capacity-feasible solution
    better than the best one found so far.

Diversification
    If the best feasible solution has not improved for `restart_after`
    iterations, the search restarts from the best solution after `kick` random
    relocations, with an empty tabu list.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field, asdict

from src.solution import evaluate

EPS = 1e-9


@dataclass
class TSParams:
    time_limit: float = 30.0          # seconds (wall clock)
    max_iters: int | None = None
    tenure: int = 15                  # base tenure; actual = tenure + U{0..tenure//2}
    neighbours: int = 15              # G (granular neighbourhood size)
    lam_init: float | None = None     # None -> max d(0,i) / 10
    lam_target: tuple = (0.25, 0.6)   # desired share of feasible iterations
    lam_every: int = 20               # adapt lam every ... iterations
    lam_factor: float = 1.25
    restart_after: int = 1500         # iterations w/o new best -> restart from best
    kick: int = 5                     # random relocations at a restart
    check_delta: bool = False         # debug: compare every delta with full evaluation


@dataclass
class TSResult:
    cost: float
    routes: list
    feasible: bool
    seed: int
    iterations: int
    time: float
    time_to_best: float
    final_lambda: float
    restarts: int
    aspirations: int
    moves: dict
    distinct_visited: int = 0         # distinct (dist, overload) states seen -> cycling indicator
    history: list = field(default_factory=list)     # (time, iteration, best_cost)
    params: dict = field(default_factory=dict)


def _ov(load, Q):
    return load - Q if load > Q else 0


def _arc(a, b):
    return (a, b) if a < b else (b, a)


def neighbour_lists(dist, n, G):
    """near[u] = the G customers closest to u.  O(n^2 log n), computed once."""
    near = [[] for _ in range(n + 1)]
    for u in range(1, n + 1):
        row = dist[u]
        near[u] = sorted((v for v in range(1, n + 1) if v != u), key=row.__getitem__)[:G]
    return near


def overload(inst, routes):
    Q, q = inst.Q, inst.demand
    return sum(_ov(sum(q[c] for c in r), Q) for r in routes)


def reduce_to_k(inst, routes, K, lam):
    """If the start solution uses more than K routes (CW on A-n45-k6 uses 7 > 6),
    dissolve the lightest routes and insert their customers at the cheapest
    position (distance + lam * extra overload). Capacity may be violated;
    the penalized search repairs it."""
    d, q, Q = inst.dist, inst.demand, inst.Q
    routes = [r[:] for r in routes if r]
    while len(routes) > K:
        routes.sort(key=lambda r: sum(q[c] for c in r))
        victim = routes.pop(0)
        loads = [sum(q[c] for c in r) for r in routes]
        for u in sorted(victim, key=lambda c: -q[c]):
            best, where = math.inf, None
            for k, r in enumerate(routes):
                pen = lam * (_ov(loads[k] + q[u], Q) - _ov(loads[k], Q))
                seq = [0] + r + [0]
                for t in range(len(seq) - 1):
                    a, b = seq[t], seq[t + 1]
                    c = d[a][u] + d[u][b] - d[a][b] + pen
                    if c < best:
                        best, where = c, (k, t)
            k, t = where
            routes[k].insert(t, u)
            loads[k] += q[u]
    return routes


class TabuSearch:
    def __init__(self, inst, params: TSParams | None = None, seed: int = 0,
                 initial_routes=None):
        self.inst = inst
        self.p = params or TSParams()
        self.seed = seed
        self.rng = random.Random(seed)
        self.n = inst.n
        self.K = inst.K if inst.K is not None else inst.n
        self.lam = self.p.lam_init or max(inst.dist[0]) / 10.0
        self.lam_min, self.lam_max = self.lam / 100.0, self.lam * 1000.0
        self.near = neighbour_lists(inst.dist, inst.n, min(self.p.neighbours, inst.n - 1))
        self.near_set = [set(x) for x in self.near]
        if initial_routes is None:
            from src.clarke_wright import clarke_wright
            initial_routes = clarke_wright(inst)[0]
        self._load_routes(reduce_to_k(inst, initial_routes, self.K, self.lam))

    # ---------------------------------------------------------------- state
    def _load_routes(self, routes):
        """(Re)build the full state from a route list.  O(n)"""
        K = self.K
        self.routes = [r[:] for r in routes if r]
        self.routes += [[] for _ in range(K - len(self.routes))]
        n = self.n
        self.route_of = [-1] * (n + 1)
        self.pos = [-1] * (n + 1)
        self.pref = [0] * (n + 1)          # load of the route up to and including c
        self.load = [0] * K
        for r in range(K):
            self._reindex(r)
        self.cur_dist = evaluate(self.inst, self.routes)
        self.cur_over = sum(_ov(L, self.inst.Q) for L in self.load)

    def _reindex(self, r):
        """Refresh route_of / pos / prefix loads of one route.  O(m_r)"""
        q = self.inst.demand
        acc = 0
        for i, c in enumerate(self.routes[r]):
            acc += q[c]
            self.route_of[c] = r
            self.pos[c] = i
            self.pref[c] = acc
        self.load[r] = acc

    def solution(self):
        return [r[:] for r in self.routes if r]

    # ---------------------------------------------------------------- search
    def run(self) -> TSResult:
        p, rng, inst = self.p, self.rng, self.inst
        d, q, Q, n = inst.dist, inst.demand, inst.Q, self.n
        near, near_set = self.near, self.near_set
        t0 = time.perf_counter()
        deadline = t0 + p.time_limit if p.time_limit else math.inf

        tabu = {}                                  # arc -> first iteration it is free again
        best_routes, best_dist = None, math.inf
        if self.cur_over == 0:
            best_routes, best_dist = self.solution(), self.cur_dist
        time_to_best = time.perf_counter() - t0
        history = [(time_to_best, 0, best_dist)]
        it = stall = restarts = aspirations = 0
        feas_window = 0
        moves = {"relocate": 0, "swap": 0, "2opt": 0, "2opt*": 0}
        customers = list(range(1, n + 1))
        visited = set()

        while time.perf_counter() < deadline and (p.max_iters is None or it < p.max_iters):
            it += 1
            routes, route_of, pos, pref, load = (self.routes, self.route_of, self.pos,
                                                 self.pref, self.load)
            lam = self.lam
            cur_dist, cur_over = self.cur_dist, self.cur_over
            empty = next((r for r in range(self.K) if not routes[r]), None)

            best_f = math.inf
            best_mv = None
            asp_used = False

            def admissible(dd, dov, added):
                """Not tabu, or aspiration (feasible and better than best)."""
                for a in added:
                    if tabu.get(a, 0) > it:
                        break
                else:
                    return True, False
                if cur_over + dov == 0 and cur_dist + dd < best_dist - EPS:
                    return True, True
                return False, False

            rng.shuffle(customers)                 # random tie-breaking
            for u in customers:
                A = route_of[u]
                ra = routes[A]
                i = pos[u]
                pu = ra[i - 1] if i > 0 else 0
                su = ra[i + 1] if i + 1 < len(ra) else 0
                qu = q[u]
                LA = load[A]
                du = d[u]
                rem = d[pu][su] - d[pu][u] - du[su]
                ovA = _ov(LA, Q)
                ov_A_minus = _ov(LA - qu, Q) - ovA

                # -- relocate u into an empty slot (opens a route) ---------------
                if empty is not None and len(ra) > 1:
                    dd = rem + d[0][u] + du[0]
                    dov = ov_A_minus + _ov(qu, Q)
                    f = dd + lam * dov
                    if f < best_f - EPS:
                        ok, asp = admissible(dd, dov, (_arc(pu, su), _arc(0, u)))
                        if ok:
                            best_f, best_mv, asp_used = f, ("rel_empty", u, empty, dd, dov), asp

                for v in near[u]:
                    B = route_of[v]
                    rb = routes[B]
                    j = pos[v]
                    pv = rb[j - 1] if j > 0 else 0
                    sv = rb[j + 1] if j + 1 < len(rb) else 0

                    if B == A:
                        # -- intra-route relocate -------------------------------
                        for before in (True, False):
                            if before:
                                x = pv if pv != u else pu
                                y = v
                            else:
                                x = v
                                y = sv if sv != u else su
                            if (x == pu and y == su) or x == u or y == u:
                                continue
                            dd = rem + d[x][u] + du[y] - d[x][y]
                            f = dd
                            if f < best_f - EPS:
                                ok, asp = admissible(dd, 0, (_arc(pu, su), _arc(x, u), _arc(u, y)))
                                if ok:
                                    best_f, asp_used = f, asp
                                    best_mv = ("rel", u, A, v, before, x, y, dd, 0)
                        continue

                    qv = q[v]
                    LB = load[B]
                    ovB = _ov(LB, Q)

                    # -- inter-route relocate (before / after v) ---------------
                    dov = ov_A_minus + _ov(LB + qu, Q) - ovB
                    pen = lam * dov
                    dd = rem + d[pv][u] + du[v] - d[pv][v]
                    f = dd + pen
                    if f < best_f - EPS:
                        ok, asp = admissible(dd, dov, (_arc(pu, su), _arc(pv, u), _arc(u, v)))
                        if ok:
                            best_f, asp_used = f, asp
                            best_mv = ("rel", u, B, v, True, pv, v, dd, dov)
                    dd = rem + d[v][u] + du[sv] - d[v][sv]
                    f = dd + pen
                    if f < best_f - EPS:
                        ok, asp = admissible(dd, dov, (_arc(pu, su), _arc(v, u), _arc(u, sv)))
                        if ok:
                            best_f, asp_used = f, asp
                            best_mv = ("rel", u, B, v, False, v, sv, dd, dov)

                    # -- swap u <-> v ------------------------------------------
                    if u < v or u not in near_set[v]:      # score each pair once
                        dd = (d[pu][v] + d[v][su] - d[pu][u] - du[su]
                              + d[pv][u] + du[sv] - d[pv][v] - d[v][sv])
                        dov = (_ov(LA - qu + qv, Q) - ovA + _ov(LB - qv + qu, Q) - ovB)
                        f = dd + lam * dov
                        if f < best_f - EPS:
                            ok, asp = admissible(dd, dov, (_arc(pu, v), _arc(v, su),
                                                           _arc(pv, u), _arc(u, sv)))
                            if ok:
                                best_f, asp_used = f, asp
                                best_mv = ("swap", u, v, dd, dov)

                    # -- 2-opt*  orientation 1: A[..u]+B[v..], B[..pv]+A[su..] ---
                    pref_pv = pref[v] - qv
                    nA = pref[u] + (LB - pref_pv)
                    nB = pref_pv + (LA - pref[u])
                    dd = du[v] + d[pv][su] - du[su] - d[pv][v]
                    dov = _ov(nA, Q) + _ov(nB, Q) - ovA - ovB
                    f = dd + lam * dov
                    if f < best_f - EPS:
                        ok, asp = admissible(dd, dov, (_arc(u, v), _arc(pv, su)))
                        if ok:
                            best_f, asp_used = f, asp
                            best_mv = ("2opt*", 1, u, v, dd, dov)
                    # -- 2-opt*  orientation 2: A[..pu]+B[sv..], B[..v]+A[u..] ---
                    pref_pu = pref[u] - qu
                    nA = pref_pu + (LB - pref[v])
                    nB = pref[v] + (LA - pref_pu)
                    dd = d[v][u] + d[pu][sv] - d[pu][u] - d[v][sv]
                    dov = _ov(nA, Q) + _ov(nB, Q) - ovA - ovB
                    f = dd + lam * dov
                    if f < best_f - EPS:
                        ok, asp = admissible(dd, dov, (_arc(v, u), _arc(pu, sv)))
                        if ok:
                            best_f, asp_used = f, asp
                            best_mv = ("2opt*", 2, u, v, dd, dov)

            # -- intra-route 2-opt (all pairs; routes are short) ------------------
            for r in range(self.K):
                rt = routes[r]
                m = len(rt)
                if m < 3:
                    continue
                seq = [0] + rt + [0]
                for a_i in range(0, m - 1):
                    a, b = seq[a_i], seq[a_i + 1]
                    dab = d[a][b]
                    for c_i in range(a_i + 2, m + 1):
                        if a_i == 0 and c_i == m:
                            continue                     # whole route reversed = same route
                        c, e = seq[c_i], seq[c_i + 1]
                        dd = d[a][c] + d[b][e] - dab - d[c][e]
                        if dd < best_f - EPS:
                            ok, asp = admissible(dd, 0, (_arc(a, c), _arc(b, e)))
                            if ok:
                                best_f, asp_used = dd, asp
                                best_mv = ("2opt", r, a_i, c_i, dd, 0)

            if best_mv is None:                          # everything tabu -> age the list
                stall += 1
                continue

            removed = self._apply(best_mv, moves)
            aspirations += asp_used
            for arc in removed:
                tabu[arc] = it + p.tenure + rng.randint(0, p.tenure // 2) + 1

            if p.check_delta:
                real = evaluate(inst, self.routes)
                real_over = sum(_ov(L, Q) for L in self.load)
                assert abs(real - self.cur_dist) < 1e-6, (best_mv, real, self.cur_dist)
                assert real_over == self.cur_over, (best_mv, real_over, self.cur_over)
                assert real_over == overload(inst, self.routes)

            visited.add((round(self.cur_dist, 6), self.cur_over))

            # -- best solution / stagnation ----------------------------------
            if self.cur_over == 0:
                feas_window += 1
                if self.cur_dist < best_dist - EPS:
                    best_routes = self.solution()
                    # resync with a full evaluation (O(n), only on a new best):
                    # keeps float round-off of the running deltas from accumulating
                    best_dist = self.cur_dist = evaluate(inst, best_routes)
                    time_to_best = time.perf_counter() - t0
                    history.append((time_to_best, it, best_dist))
                    stall = 0
                else:
                    stall += 1
            else:
                stall += 1

            # -- adaptive penalty --------------------------------------------
            if it % p.lam_every == 0:
                share = feas_window / p.lam_every
                if share < p.lam_target[0]:
                    self.lam = min(self.lam * p.lam_factor, self.lam_max)
                elif share > p.lam_target[1]:
                    self.lam = max(self.lam / p.lam_factor, self.lam_min)
                feas_window = 0

            # -- diversification: restart from the best with a random kick ----
            if p.restart_after and stall >= p.restart_after:
                self._load_routes(best_routes if best_routes else self.solution())
                self._kick(p.kick)
                tabu.clear()
                restarts += 1
                stall = 0

        elapsed = time.perf_counter() - t0
        history.append((elapsed, it, best_dist))
        feasible = best_routes is not None
        if not feasible:                                 # never reached a feasible solution
            best_routes, best_dist = self.solution(), self.cur_dist
        cost = evaluate(inst, best_routes)               # independent full re-evaluation
        assert abs(cost - best_dist) < 1e-6
        return TSResult(cost=cost, routes=best_routes, feasible=feasible, seed=self.seed,
                        iterations=it, time=elapsed, time_to_best=time_to_best,
                        final_lambda=self.lam, restarts=restarts, aspirations=aspirations,
                        moves=moves, distinct_visited=len(visited), history=history, params=asdict(p))

    # ---------------------------------------------------------------- moves
    def _apply(self, mv, moves):
        """Apply a move, update the state in O(m_A + m_B), return the removed arcs."""
        routes, pos, route_of = self.routes, self.pos, self.route_of
        kind = mv[0]
        dd, dov = mv[-2], mv[-1]

        def nb(r, i):
            rt = routes[r]
            return (rt[i - 1] if i > 0 else 0), (rt[i + 1] if i + 1 < len(rt) else 0)

        if kind == "rel_empty":
            _, u, E, _, _ = mv
            A, i = route_of[u], pos[u]
            pu, su = nb(A, i)
            routes[A].pop(i)
            routes[E].append(u)
            removed = [_arc(pu, u), _arc(u, su)]
            self._reindex(A); self._reindex(E)
            moves["relocate"] += 1
        elif kind == "rel":
            _, u, B, v, before, x, y, _, _ = mv
            A, i = route_of[u], pos[u]
            pu, su = nb(A, i)
            routes[A].pop(i)
            j = routes[B].index(v) if A == B else pos[v]
            routes[B].insert(j if before else j + 1, u)
            removed = [_arc(pu, u), _arc(u, su), _arc(x, y)]
            self._reindex(A)
            if B != A:
                self._reindex(B)
            moves["relocate"] += 1
        elif kind == "swap":
            _, u, v, _, _ = mv
            A, i, B, j = route_of[u], pos[u], route_of[v], pos[v]
            pu, su = nb(A, i)
            pv, sv = nb(B, j)
            routes[A][i], routes[B][j] = v, u
            removed = [_arc(pu, u), _arc(u, su), _arc(pv, v), _arc(v, sv)]
            self._reindex(A); self._reindex(B)
            moves["swap"] += 1
        elif kind == "2opt*":
            _, orient, u, v, _, _ = mv
            A, i, B, j = route_of[u], pos[u], route_of[v], pos[v]
            ra, rb = routes[A], routes[B]
            pu, su = nb(A, i)
            pv, sv = nb(B, j)
            if orient == 1:
                routes[A], routes[B] = ra[:i + 1] + rb[j:], rb[:j] + ra[i + 1:]
                removed = [_arc(u, su), _arc(pv, v)]
            else:
                routes[A], routes[B] = ra[:i] + rb[j + 1:], rb[:j + 1] + ra[i:]
                removed = [_arc(pu, u), _arc(v, sv)]
            self._reindex(A); self._reindex(B)
            moves["2opt*"] += 1
        else:                                            # intra-route 2-opt
            _, r, a_i, c_i, _, _ = mv
            seq = [0] + routes[r] + [0]
            removed = [_arc(seq[a_i], seq[a_i + 1]), _arc(seq[c_i], seq[c_i + 1])]
            seq[a_i + 1:c_i + 1] = seq[a_i + 1:c_i + 1][::-1]
            routes[r] = seq[1:-1]
            self._reindex(r)
            moves["2opt"] += 1

        self.cur_dist += dd
        self.cur_over += dov
        return removed

    def _kick(self, k):
        """k random relocations (capacity may be violated); full state rebuild."""
        rng = self.rng
        routes = [r[:] for r in self.routes]
        for _ in range(k):
            nonempty = [r for r in range(len(routes)) if routes[r]]
            A = rng.choice(nonempty)
            u = routes[A].pop(rng.randrange(len(routes[A])))
            B = rng.choice([r for r in range(len(routes)) if r != A and routes[r]] or [A])
            routes[B].insert(rng.randrange(len(routes[B]) + 1), u)
        self._load_routes(routes)


def tabu_search(inst, time_limit=30.0, seed=0, initial_routes=None, **kw) -> TSResult:
    """Entry point used by experiments/run_experiments.py (run_ts):

        from src.ts import tabu_search
        res = tabu_search(inst, time_limit=30, seed=s, initial_routes=cw_routes)
        res.cost, res.routes, res.history, res.time, res.time_to_best
    """
    params = TSParams(time_limit=time_limit, **kw)
    if not params.time_limit and params.max_iters is None:
        raise ValueError("give time_limit or max_iters")
    return TabuSearch(inst, params, seed, initial_routes).run()


def neighbourhood_size(ts):
    """Number of candidate moves evaluated in one iteration in the current state
    (used for the Task 6 analysis): n*(1) empty-slot relocations + per (u, v in near(u)):
    2 relocations or 2 intra relocations, swap, 2 x 2-opt*, + intra 2-opt pairs."""
    total = 0
    for u in range(1, ts.n + 1):
        total += 1
        for v in ts.near[u]:
            if ts.route_of[v] == ts.route_of[u]:
                total += 2                                   # intra relocate before/after
            else:
                total += 4                                   # 2 relocate + 2 x 2-opt*
                if u < v or u not in ts.near_set[v]:             # swap is scored once per pair
                    total += 1
    for r in ts.routes:
        m = len(r)
        if m >= 3:
            total += (m - 1) * m // 2 - 1
    return total
