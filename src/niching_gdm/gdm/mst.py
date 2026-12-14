import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from numpy.typing import NDArray


def mst_diversity(population: NDArray[np.float64]) -> float:
    """集団内の個体間の最小全域木の距離を計算する"""
    pop = np.unique(population, axis = 0)
    dist_matrix = cdist(pop, pop)
    mst = minimum_spanning_tree(dist_matrix)
    return mst.toarray().sum()
