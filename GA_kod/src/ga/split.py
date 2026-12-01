"""
Split procedure (Prins 2004): optimal decoding of a giant tour into
capacity-feasible routes.

Giant tour  T = (t_1, ..., t_n)  -- a permutation of the customers.

Auxiliary DAG H:
  * nodes 0, 1, ..., n           (node j = "the first j customers of T are served")
  * arc (i, j) for 0 <= i < j <= n exists iff the sub-sequence t_{i+1} .. t_j
    fits into one vehicle:  sum_{k=i+1..j} q(t_k) <= Q
  * cost(i, j) = d(0, t_{i+1}) + sum_{k=i+1..j-1} d(t_k, t_{k+1}) + d(t_j, 0)
    = length of the route 0 -> t_{i+1} -> ... -> t_j -> 0

All arcs go from a smaller to a larger index, so H is acyclic and the optimal
split is a shortest 0 -> n path, solved by DP in topological order:

    V[0] = 0
    V[j] = min_{i < j, arc (i,j) exists} ( V[i] + cost(i, j) )

cost(i, j+1) is obtained from cost(i, j) in O(1):
    cost(i, j+1) = cost(i, j) - d(t_j, 0) + d(t_j, t_{j+1}) + d(t_{j+1}, 0)
so the whole DP costs O(#arcs) = O(n^2) in the worst case, and O(n * L) if a
route can contain at most L customers (the inner loop stops as soon as the
load exceeds Q).

`split_limited` adds the fleet bound K (at most K routes) with a layered DP:
    W[k][j] = min cost to serve the first j customers with exactly k routes
              -> O(K * n * L).
`split_penalized` is the same layered DP but allows overloaded routes with a
penalty lam * overload; it is only used for tours that admit no feasible
K-route split (tight instances such as A-n45-k6 / A-n80-k10).
"""
from __future__ import annotations

INF = float("inf")

# how often each decoding branch is used (for the Task 6 analysis)
DECODE_STATS = {"unlimited": 0, "limited": 0, "penalized": 0}


def split(tour, dist, demand, Q):
    """Unlimited-fleet Split. Returns (cost, pred) where pred[j] = i means the
    last route on the shortest path to node j serves t_{i+1}..t_j."""
    n = len(tour)
    V = [INF] * (n + 1)
    pred = [-1] * (n + 1)
    V[0] = 0.0
    d0 = dist[0]
    for i in range(n):
        Vi = V[i]
        if Vi == INF:
            continue
        load = 0
        cost = 0.0
        j = i
        while j < n:
            c = tour[j]                       # customer t_{j+1}
            load += demand[c]
            if load > Q:
                break
            if j == i:
                cost = d0[c] + dist[c][0]
            else:
                p = tour[j - 1]
                cost += -dist[p][0] + dist[p][c] + dist[c][0]
            if Vi + cost < V[j + 1]:
                V[j + 1] = Vi + cost
                pred[j + 1] = i
            j += 1
    return V[n], pred


def split_limited(tour, dist, demand, Q, K):
    """Split with at most K routes. Returns (cost, pred_layers, k_best) or
    (INF, None, None) if no K-route split of this tour exists."""
    n = len(tour)
    W_prev = [INF] * (n + 1)
    W_prev[0] = 0.0
    preds = []
    best, k_best = INF, None
    d0 = dist[0]
    for k in range(1, K + 1):
        W = [INF] * (n + 1)
        pred = [-1] * (n + 1)
        for i in range(n):
            Vi = W_prev[i]
            if Vi == INF:
                continue
            load = 0
            cost = 0.0
            j = i
            while j < n:
                c = tour[j]
                load += demand[c]
                if load > Q:
                    break
                if j == i:
                    cost = d0[c] + dist[c][0]
                else:
                    p = tour[j - 1]
                    cost += -dist[p][0] + dist[p][c] + dist[c][0]
                if Vi + cost < W[j + 1]:
                    W[j + 1] = Vi + cost
                    pred[j + 1] = i
                j += 1
        preds.append(pred)
        if W[n] < best:
            best, k_best = W[n], k
        W_prev = W
    if best == INF:
        return INF, None, None
    return best, preds, k_best


def routes_from_pred(tour, pred):
    routes = []
    j = len(tour)
    while j > 0:
        i = pred[j]
        routes.append(list(tour[i:j]))
        j = i
    routes.reverse()
    return routes


def routes_from_layers(tour, preds, k_best):
    routes = []
    j = len(tour)
    for k in range(k_best, 0, -1):
        i = preds[k - 1][j]
        routes.append(list(tour[i:j]))
        j = i
    routes.reverse()
    return routes


def split_penalized(tour, dist, demand, Q, K, lam, cap):
    """K-limited Split that ACCEPTS overloaded routes (load up to `cap`) with
    cost  distance + lam * max(0, load - Q).   O(K * n * L') where L' is the
    max. number of customers whose demand fits into `cap`.
    Returns (penalized_cost, routes) or (INF, None)."""
    n = len(tour)
    W_prev = [INF] * (n + 1)
    W_prev[0] = 0.0
    preds = []
    best, k_best = INF, None
    d0 = dist[0]
    for k in range(1, K + 1):
        W = [INF] * (n + 1)
        pred = [-1] * (n + 1)
        for i in range(n):
            Vi = W_prev[i]
            if Vi == INF:
                continue
            load = 0
            cost = 0.0
            j = i
            while j < n:
                c = tour[j]
                load += demand[c]
                if load > cap:
                    break
                if j == i:
                    cost = d0[c] + dist[c][0]
                else:
                    p = tour[j - 1]
                    cost += -dist[p][0] + dist[p][c] + dist[c][0]
                val = Vi + cost + (lam * (load - Q) if load > Q else 0.0)
                if val < W[j + 1]:
                    W[j + 1] = val
                    pred[j + 1] = i
                j += 1
        preds.append(pred)
        if W[n] < best:
            best, k_best = W[n], k
        W_prev = W
    if best == INF:
        return INF, None
    return best, routes_from_layers(tour, preds, k_best)


def _dist_and_overload(routes, dist, demand, Q):
    tot, over = 0.0, 0
    for r in routes:
        tot += dist[0][r[0]] + dist[r[-1]][0]
        for a, b in zip(r, r[1:]):
            tot += dist[a][b]
        load = sum(demand[c] for c in r)
        if load > Q:
            over += load - Q
    return tot, over


def decode(tour, inst, lam=1.0):
    """Decode a giant tour into (distance, routes, overload).

    1. Unlimited Split (O(nL)); if it uses <= K routes -> optimal, feasible.
    2. Else K-limited Split (O(KnL)); if a K-route split exists -> feasible.
    3. Else (the tour cannot be cut into <= K capacity-feasible routes -- the
       Bin Packing part of CVRP) -> penalized K-limited Split that allows
       overloaded routes; fitness = distance + lam * overload.
    overload == 0  <=>  the decoded solution is feasible.
    """
    dist, demand, Q, K = inst.dist, inst.demand, inst.Q, inst.K
    cost, pred = split(tour, dist, demand, Q)
    routes = routes_from_pred(tour, pred)
    if K is None or len(routes) <= K:
        DECODE_STATS["unlimited"] += 1
        return cost, routes, 0
    cost_k, preds, k_best = split_limited(tour, dist, demand, Q, K)
    if cost_k < INF:
        DECODE_STATS["limited"] += 1
        return cost_k, routes_from_layers(tour, preds, k_best), 0
    DECODE_STATS["penalized"] += 1
    total = sum(demand)
    for cap in (int(1.5 * Q), total):            # second pass always succeeds
        pc, routes_p = split_penalized(tour, dist, demand, Q, K, lam, cap)
        if routes_p is not None:
            d, over = _dist_and_overload(routes_p, dist, demand, Q)
            return d, routes_p, over
    raise RuntimeError("unreachable")


def routes_to_tour(routes):
    """Concatenate routes into a giant tour (used to seed the GA with e.g. the
    Clarke-Wright solution, and after local search -- Lamarckian learning)."""
    return [c for r in routes for c in r]
