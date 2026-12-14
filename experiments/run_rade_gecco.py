"""GECCO'2024/2025 ベンチマーク関数に対して、コンペ設定で RaDE を実行する

既定: PID=1..16 x dim=2,5,10,20 x PIN=1..15, 各1 run = 960 run
Score は (960 run x {PR, F1} x 5 閾値) の平均
"""
import argparse
import csv
import os
import numpy as np
from multiprocessing import Pool

from niching_gdm.benchmarks.gecco2025.adapter import GECCO2025Problem, score_solutions, EPSILONS
from niching_gdm.rade import RaDE

HEADER = ["pid", "pin", "dim", "eps", "PR", "precision", "F1", "n_reported"]


def process_task(task):
    pid, pin, dim = task
    f = GECCO2025Problem(pid, pin, dim)
    D = f.get_dimension()
    lb, ub = f.get_bounds()
    na = RaDE(f, D, f.get_maxfes(), ub, lb, M=20 * 25, N=25)
    na.optimize()

    # 報告解 = 解アーカイブ + 終了時の各ニッチの代表解(シード)
    reported = [np.asarray(s) for s in na.solution_archive]
    if na.N > 0 and na.seeds is not None:
        reported += [np.asarray(s) for s in na.seeds]
    reported = np.array(reported).reshape(-1, D)

    rows = []
    for eps in EPSILONS:
        pr, prec, f1, n_rep = score_solutions(reported, f, eps)
        rows.append([pid, pin, dim, eps, pr, prec, f1, n_rep])
    return rows


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((int(r["pid"]), int(r["pin"]), int(r["dim"])))
    return done


def summarize(path, out_summary):
    import pandas as pd
    df = pd.read_csv(path)
    df["score"] = (df["PR"] + df["F1"]) / 2
    print(f"\nRuns: {len(df.groupby(['pid', 'pin', 'dim']))}")
    print(f"Overall: mean PR={df['PR'].mean():.4f}, mean F1={df['F1'].mean():.4f}, "
          f"Score={df['score'].mean():.4f}")
    by_dim = df.groupby("dim")[["PR", "F1", "score"]].mean()
    by_pid = df.groupby("pid")[["PR", "F1", "score"]].mean()
    print("\nBy dim:\n", by_dim.round(4))
    print("\nBy pid:\n", by_pid.round(4))
    by_dim.to_csv(out_summary + "_by_dim.csv")
    by_pid.to_csv(out_summary + "_by_pid.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 5, 10, 20])
    parser.add_argument("--pids", type=int, nargs="+", default=list(range(1, 17)))
    parser.add_argument("--pins", type=int, nargs="+", default=list(range(1, 16)))
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--out", default="res_gecco")
    parser.add_argument("--dry-run", action="store_true", help="タスク数の表示のみ")
    args = parser.parse_args()

    raw_path = f"{args.out}_raw.csv"
    tasks = [(pid, pin, dim) for dim in args.dims for pid in args.pids for pin in args.pins]
    done = load_done(raw_path)
    todo = [t for t in tasks if t not in done]
    print(f"Total tasks: {len(tasks)}, already done: {len(tasks) - len(todo)}, to run: {len(todo)}")
    if args.dry_run:
        return

    new_file = not os.path.exists(raw_path)
    with open(raw_path, "a", newline="") as fh, Pool(processes=args.processes) as pool:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(HEADER)
        for n, rows in enumerate(pool.imap_unordered(process_task, todo), 1):
            writer.writerows(rows)
            fh.flush()
            r = rows[-1]
            print(f"[{n}/{len(todo)}] pid={r[0]} pin={r[1]} dim={r[2]} "
                  f"PR(eps={r[3]:g})={r[4]:.3f} F1={r[6]:.3f}")

    summarize(raw_path, args.out)


if __name__ == "__main__":
    main()
