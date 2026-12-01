"""
Memetic component (bonus): quick local search applied to GA offspring.

Objective: distance + lam * overload   (overload = sum over routes of
max(0, load - Q)); with lam > 0 the search also repairs capacity violations.

Moves (both with O(1) delta evaluation):

* Intra-route 2-opt. Remove arcs (a, b) and (c, e), reconnect as (a, c) and
  (b, e), reversing b..c:
      delta = d(a, c) + d(b, e) - d(a, b) - d(c, e)
  (d is symmetric, so the reversed segment keeps its length; loads unchanged.)

* Inter-route relocate. Move customer u (between p and s in route A) to
  between x and y in route B != A:
      delta_dist = d(p, s) - d(p, u) - d(u, s) + d(x, u) + d(u, y) - d(x, y)
      delta_pen  = lam * ( ov(L_A - q_u) - ov(L_A) + ov(L_B + q_u) - ov(L_B) )
  with ov(L) = max(0, L - Q). Only the G nearest neighbours v of u are tried
  as insertion points (insert directly before or after v) -- a "granular"
  neighbourhood -- so one pass costs O(n * G) instead of O(n^2).

* Inter-route swap. Exchange u (route A, between p and s) with v (route B,
  between pv and sv), v in near(u):
      delta_dist = d(p, v) + d(v, s) - d(p, u) - d(u, s)
                 + d(pv, u) + d(u, sv) - d(pv, v) - d(v, sv)
      delta_pen  = lam * ( ov(L_A - q_u + q_v) - ov(L_A)
                         + ov(L_B - q_v + q_u) - ov(L_B) )
  Swap is what repairs capacity on very tight instances (A-n45-k6 is 98.8%
  full): a pure relocate needs free space in the receiving route.

First improvement; repeat until no improving move (or a pass limit).
"""
from __future__ import annotations

EPS = 1e-9


def two_opt_route(route, dist, max_passes=50):
    """Improve one route in place with first-improvement 2-opt.
    Returns the total gain (>= 0)."""
    m = len(route)
    if m < 3:
        return 0.0
    seq = [0] + route + [0]               # positions 0 .. m+1
    gain = 0.0
    for _ in range(max_passes):
        improved = False
        for i in range(0, m - 1):          # arc (seq[i], seq[i+1])
            a, b = seq[i], seq[i + 1]
            dab = dist[a][b]
            for j in range(i + 2, m + 1):  # arc (seq[j], seq[j+1])
                c, e = seq[j], seq[j + 1]
                delta = dist[a][c] + dist[b][e] - dab - dist[c][e]
                if delta < -EPS:
                    seq[i + 1:j + 1] = seq[i + 1:j + 1][::-1]
                    gain -= delta
                    improved = True
                    b = seq[i + 1]
                    dab = dist[a][b]
        if not improved:
            break
    route[:] = seq[1:-1]
    return gain


def neighbour_lists(dist, n, G=10):
    """near[u] = the G customers closest to u.  O(n^2 log n), computed once."""
    near = [[] for _ in range(n + 1)]
    for u in range(1, n + 1):
        row = dist[u]
        near[u] = sorted((v for v in range(1, n + 1) if v != u), key=row.__getitem__)[:G]
    return near


def _ov(load, Q):
    return load - Q if load > Q else 0


def relocate_pass(routes, dist, demand, Q, lam, near, rng=None):
    """One sweep of granular inter-route relocate + swap: for every customer u
    the best move among {relocate u next to v, swap u and v : v in near(u)}
    is applied if it improves.
    Modifies `routes` in place; returns the gain in penalized cost."""
    route_of, pos = {}, {}
    loads = []
    for r_id, r in enumerate(routes):
        loads.append(sum(demand[c] for c in r))
        for p_, c in enumerate(r):
            route_of[c], pos[c] = r_id, p_

    def reindex(r_id):
        for p_, c in enumerate(routes[r_id]):
            route_of[c], pos[c] = r_id, p_

    customers = list(route_of)
    if rng is not None:
        rng.shuffle(customers)
    gain = 0.0
    for u in customers:
        A = route_of[u]
        ra = routes[A]
        i = pos[u]
        p = ra[i - 1] if i > 0 else 0
        s = ra[i + 1] if i + 1 < len(ra) else 0
        qu = demand[u]
        rem = dist[p][s] - dist[p][u] - dist[u][s]
        pen_a = lam * (_ov(loads[A] - qu, Q) - _ov(loads[A], Q))
        best, best_move = -EPS, None
        for v in near[u]:
            B = route_of[v]
            if B == A:
                continue
            rb = routes[B]
            j = pos[v]
            # --- swap u <-> v (exchange between routes A and B) -------------
            qv = demand[v]
            pv = rb[j - 1] if j > 0 else 0
            sv = rb[j + 1] if j + 1 < len(rb) else 0
            delta = (dist[p][v] + dist[v][s] - dist[p][u] - dist[u][s]
                     + dist[pv][u] + dist[u][sv] - dist[pv][v] - dist[v][sv]
                     + lam * (_ov(loads[A] - qu + qv, Q) - _ov(loads[A], Q)
                              + _ov(loads[B] - qv + qu, Q) - _ov(loads[B], Q)))
            if delta < best:
                best, best_move = delta, ("swap", B, j)
            # --- relocate u next to v ----------------------------------------
            pen = pen_a + lam * (_ov(loads[B] + qu, Q) - _ov(loads[B], Q))
            # insert before v: between x=pred(v) and v
            x = rb[j - 1] if j > 0 else 0
            delta = rem + dist[x][u] + dist[u][v] - dist[x][v] + pen
            if delta < best:
                best, best_move = delta, ("rel", B, j)
            # insert after v: between v and y=succ(v)
            y = rb[j + 1] if j + 1 < len(rb) else 0
            delta = rem + dist[v][u] + dist[u][y] - dist[v][y] + pen
            if delta < best:
                best, best_move = delta, ("rel", B, j + 1)
        if best_move is not None:
            kind, B, j = best_move
            if kind == "rel":
                ra.pop(i)
                routes[B].insert(j, u)
                loads[A] -= qu
                loads[B] += qu
            else:
                v = routes[B][j]
                ra[i], routes[B][j] = v, u
                loads[A] += demand[v] - qu
                loads[B] += qu - demand[v]
            reindex(A)
            reindex(B)
            gain -= best
    routes[:] = [r for r in routes if r]          # drop emptied routes
    return gain


def improve(routes, inst, lam, near, rng=None, max_rounds=10):
    """Alternate relocate and 2-opt until neither improves (or max_rounds).
    Returns the total gain in penalized cost."""
    total = 0.0
    for _ in range(max_rounds):
        g = relocate_pass(routes, inst.dist, inst.demand, inst.Q, lam, near, rng)
        g += sum(two_opt_route(r, inst.dist) for r in routes)
        total += g
        if g <= 1e-9:
            break
    return total
