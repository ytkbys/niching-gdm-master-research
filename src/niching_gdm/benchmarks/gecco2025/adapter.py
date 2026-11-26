"""GECCO2025 ベンチマーク (ProblemMM) を RaDE から使うためのアダプター.

ProblemMM は最小化問題だが RaDE は最大化を前提としているため,
evaluate() は目的関数値の符号を反転して返す.
"""
import numpy as np
from scipy.spatial.distance import cdist

from .ProblemMM import ProblemMM

EPSILONS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)


class GECCO2025Problem:
    def __init__(self, pid, ins_no, dim):
        self.problem = ProblemMM(pid, ins_no, dim)
        self.problem.form()

    def evaluate(self, x):
        """最大化問題として評価 (-f). 1点なら float, 複数点なら配列を返す."""
        y = -self.problem.func_eval(x)
        return float(y[0]) if y.size == 1 else y

    def get_dimension(self):
        return self.problem.dim

    def get_maxfes(self):
        return self.problem.maxEval

    def get_lbound(self, k=0):
        return self.problem.lowBound

    def get_ubound(self, k=0):
        return self.problem.upBound

    def get_no_goptima(self):
        return self.problem.numGlobMin

    def get_fitness_goptima(self):
        return -self.problem.globMinF

    def get_bounds(self):
        D = self.get_dimension()
        return (np.full(D, float(self.problem.lowBound)),
                np.full(D, float(self.problem.upBound)))


def score_solutions(sols, f, eps):
    """報告解集合の (PR, Precision, F1, 報告解数) を返す.

    有効解: |f(x) - f*| <= eps かつ, ある大域解 k について ||x - x_k|| < nichRad[k].
    同一の大域解に対する有効解は1つだけを distinct とみなす.
    PR = distinct数 / 大域解数 (= Recall), Precision = distinct数 / 報告解数.
    """
    sols = np.atleast_2d(sols)
    n_reported = sols.shape[0]
    n_goptima = f.get_no_goptima()
    if n_reported == 0:
        return 0.0, 0.0, 0.0, 0
    n_distinct = count_goptima(sols, f, eps)
    pr = n_distinct / n_goptima
    precision = n_distinct / n_reported
    f1 = 2 * pr * precision / (pr + precision) if pr + precision > 0 else 0.0
    return pr, precision, f1, n_reported


def count_goptima(pop, f, eps):
    """達成した大域解の数を返す.

    大域解 k は, |f(x) - f*| <= eps かつ ||x - x_k|| < nichRad[k] を満たす解 x が
    1つでも存在すれば達成とみなす.
    """
    pop = np.atleast_2d(pop)
    prob = f.problem
    fits = np.array([f.evaluate(x) for x in pop])
    ok = np.abs(fits - f.get_fitness_goptima()) <= eps
    if not ok.any():
        return 0
    cand = pop[ok]
    gx = np.atleast_2d(prob.globMinX)
    dist = cdist(gx, cand)  # (numGlobMin, n_cand)
    rad = np.broadcast_to(np.asarray(prob.nichRad, dtype=float), (gx.shape[0],))
    return int(np.sum((dist < rad[:, None]).any(axis=1)))
