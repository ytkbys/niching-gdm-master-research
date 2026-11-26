import numpy as np
import pytest

from niching_gdm.benchmarks.cec2013.cec2013 import CEC2013


def test_cec2013_f1_properties():
    f = CEC2013(1)
    assert f.get_no_goptima() == 2
    assert f.get_dimension() == 1
    assert f.get_fitness_goptima() == pytest.approx(200.0)


def test_rade_finds_both_optima_on_f1():
    import random
    from niching_gdm.rade import RaDE
    from niching_gdm.benchmarks.cec2013.cec2013 import how_many_goptima

    random.seed(0)
    np.random.seed(0)
    f = CEC2013(1)
    D = f.get_dimension()
    ub = np.array([f.get_ubound(k) for k in range(D)])
    lb = np.array([f.get_lbound(k) for k in range(D)])
    algo = RaDE(f, D, f.get_maxfes(), ub, lb, M=100, N=5)
    algo.optimize()

    if algo.solution_archive == []:
        pop = algo.population
    else:
        pop = np.vstack((np.array(algo.solution_archive), algo.population))
    count, _ = how_many_goptima(pop, f, 1e-5)
    assert count == f.get_no_goptima()