import numpy as np
from scipy.spatial.distance import cdist
from numpy.typing import NDArray


def pairwise_diversity(population: NDArray[np.float64]) -> float: 
    """集団内の個体間の平均距離を計算する"""
    data =  np.copy(population)
    distance_matrix = cdist(data, data)
    row_sums = np.sum(distance_matrix, axis=1)
    mean_distances = row_sums / (len(data) - 1)
    average_distance = np.mean(mean_distances)
    return average_distance

