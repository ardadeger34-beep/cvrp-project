"""Tabu Search (Person 3).

Uses Person 1's data layer: src.instance.Instance, src.solution.evaluate/check,
and Person 1's Clarke-Wright solution as the starting point.
"""
from .tabu import TSParams, TSResult, TabuSearch, tabu_search, reduce_to_k

__all__ = ["TSParams", "TSResult", "TabuSearch", "tabu_search", "reduce_to_k"]
