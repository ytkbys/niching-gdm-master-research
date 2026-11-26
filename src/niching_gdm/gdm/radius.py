import numpy as np
from scipy.spatial.distance import cdist
from numpy.typing import NDArray

def radius_diversity(population: NDArray[np.float64])-> float: 
    """集団内の個体間のRadius"多様性を計算する"""
    dist_matrix = cdist(population, population)
    sigma = np.max(dist_matrix)
    max_indices = np.array(np.where(dist_matrix == sigma))[:, 0]
    selected_indices = [max_indices[0], max_indices[1]]
    d_rad = [0, sigma]
    unselected_indices = set(range(len(population))) - set(selected_indices)
    shortest_distances_list = np.min(dist_matrix[list(unselected_indices)][:, selected_indices], axis=1)
    while len(d_rad) < len(population): 
        max_idx = np.argmax(shortest_distances_list)
        sigma = shortest_distances_list[max_idx]
        new_idx = list(unselected_indices)[max_idx]
        selected_indices.append(new_idx)
        unselected_indices.remove(new_idx)
        d_rad.append(sigma)
        new_distances = dist_matrix[list(unselected_indices), new_idx]
        shortest_distances_list = np.delete(shortest_distances_list, max_idx)
        shortest_distances_list = np.minimum(shortest_distances_list, new_distances)
    return np.sum(d_rad)