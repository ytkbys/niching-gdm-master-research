import numpy as np
import pytest

from niching_gdm.gdm import (
    l_diversity,
    mst_diversity,
    pairwise_diversity,
    radius_diversity,
)


def test_pairwise_diversity_collinear_points():
    # 点0: (1+2)/2, 点1: (1+1)/2, 点2: (2+1)/2 の平均 = 4/3
    pop = np.array([[0.0], [1.0], [2.0]])
    assert pairwise_diversity(pop) == pytest.approx(4 / 3)


def test_mst_diversity_ignores_duplicates():
    # 最小全域木の辺は 0-1 (長さ1) と 1-3 (長さ2)。重複点は無視される
    pop = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [0.0, 0.0]])
    assert mst_diversity(pop) == pytest.approx(3.0)


def test_radius_diversity_three_points():
    # 最遠点対(0と3) → d=[0, 3]、残り点1の最近傍距離は1 → 合計4
    pop = np.array([[0.0], [1.0], [3.0]])
    assert radius_diversity(pop) == pytest.approx(4.0)


def test_l_diversity_single_point_fills_unit_square():
    pop = np.array([[0.5, 0.5]])
    assert l_diversity(pop, [1, 1], [0, 0]) == pytest.approx(1.0)


def test_l_diversity_two_separated_points_cover_whole_area():
    pop = np.array([[0.1, 0.1], [0.9, 0.9]])
    assert l_diversity(pop, [1, 1], [0, 0]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metric",
    [pairwise_diversity, mst_diversity, radius_diversity],
)
def test_metrics_do_not_depend_on_individual_order(metric):
    rng = np.random.default_rng(0)
    pop = rng.random((20, 3))
    shuffled = pop[rng.permutation(len(pop))]
    assert metric(pop) == pytest.approx(metric(shuffled))