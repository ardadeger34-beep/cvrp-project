"""Genetic Algorithm (giant tour + Split) -- Person 2.

Uses Person 1's data layer: src.instance.Instance, src.solution.evaluate/check.
"""
from .split import split, split_limited, decode, routes_to_tour
from .genetic import GAParams, GAResult, GeneticAlgorithm, solve

__all__ = ["split", "split_limited", "decode", "routes_to_tour",
           "GAParams", "GAResult", "GeneticAlgorithm", "solve"]
