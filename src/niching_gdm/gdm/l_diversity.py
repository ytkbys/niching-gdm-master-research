from shapely.geometry import box
from shapely.ops import unary_union
import numpy as np
from numpy.typing import NDArray

def l_diversity(population: NDArray[np.float64], upper_bounds: list, lower_bounds: list) -> float:
    """集団内の個体間のL多様性を計算する"""
    num_vectors = len(population)
    population = np.unique(population, axis = 0)

    volume = np.prod(np.array(upper_bounds) - np.array(lower_bounds))
    l = (volume / num_vectors) ** (1 / len(lower_bounds))
    half_l = l / 2

    hypercubes = [
        box(*((np.array(x) - half_l).tolist() +
              (np.array(x) + half_l).tolist()))
        for x in population
    ]
    return unary_union(hypercubes).area