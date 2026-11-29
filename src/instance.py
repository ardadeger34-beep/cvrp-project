# src/instance.py
import math


class Instance:
    def __init__(self, name, coords, demand, Q, K=None, bks=None,
                 penalty=0, round_dist=True):
        self.name = name
        self.coords = coords      # index 0 = depot, 1..n = customer
        self.demand = demand      # demand[0] = 0
        self.Q = Q
        self.K = K
        self.bks = bks
        self.penalty = penalty
        self.round_dist = round_dist
        self.n = len(coords) - 1
        self.dist = self._build_dist()

    @staticmethod
    def side(x):
        """Bosphorus border: x < 500 -> European (0), x >= 500 -> Asia (1)."""
        return 0 if x < 500 else 1

    def _build_dist(self):
        size = self.n + 1
        dist = [[0] * size for _ in range(size)]

        for i in range(size):
            xi, yi = self.coords[i]
            for j in range(i + 1, size):
                xj, yj = self.coords[j]

                d = math.hypot(xi - xj, yi - yj)

                if self.penalty > 0 and self.side(xi) != self.side(xj):
                    d += self.penalty

                if self.round_dist:
                    d = round(d)

                dist[i][j] = d
                dist[j][i] = d

        return dist