"""CEC2013 ベンチマーク関数 (f1~f20) に対して RaDE を実行する

既定: f1..f20 x 50 run = 1000 run
報告解 = 最終世代の母集団 + 解アーカイブ
保存:
  {out}_raw.csv      関数番号 x 実行回数ごとの PR, SR
  {out}_by_func.csv  関数ごとの PR, SR の平均
PR: 発見した大域解の割合, SR: 全大域解を発見できたら1 (平均が成功率)
"""
import argparse
import csv
import os
import numpy as np
from multiprocessing import Pool

from niching_gdm.benchmarks.cec2013.cec2013 import CEC2013, how_many_goptima
from niching_gdm.rade import RaDE

HEADER = ["fid", "run", "PR", "SR"]
ACCURACY = 1e-5


def process_task(task):
    fid, run = task
    f = CEC2013(fid)
    D = f.get_dimension()
    ub = np.array([f.get_ubound(k) for k in range(D)])
    lb = np.array([f.get_lbound(k) for k in range(D)])
    na = RaDE(f, D, f.get_maxfes(), ub, lb, M=20 * 25, N=25)
    na.optimize()

    # 報告解 = 最終世代の母集団 + 解アーカイブ
    if len(na.solution_archive) == 0:
        reported = na.population
    else:
        reported = np.vstack((np.array(na.solution_archive), na.population))

    count, _ = how_many_goptima(reported, CEC2013(fid), ACCURACY)
    n_goptima = f.get_no_goptima()
    pr = count / n_goptima
    sr = 1 if count == n_goptima else 0
    return [fid, run, pr, sr]


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((int(r["fid"]), int(r["run"])))
    return done


def summarize(path, out_summary):
    import pandas as pd
    df = pd.read_csv(path)
    by_func = df.groupby("fid")[["PR", "SR"]].mean()
    print(f"\nRuns: {len(df)}")
    print(f"Overall: mean PR={df['PR'].mean():.4f}, mean SR={df['SR'].mean():.4f}")
    print("\nBy function:\n", by_func.round(4))
    by_func.to_csv(out_summary + "_by_func.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--funcs", type=int, nargs="+", default=list(range(1, 21)))
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--out", default="res_cec")
    parser.add_argument("--dry-run", action="store_true", help="タスク数の表示のみ")
    args = parser.parse_args()

    raw_path = f"{args.out}_raw.csv"
    tasks = [(fid, run) for fid in args.funcs for run in range(1, args.runs + 1)]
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
        for n, row in enumerate(pool.imap_unordered(process_task, todo), 1):
            writer.writerow(row)
            fh.flush()
            print(f"[{n}/{len(todo)}] f={row[0]} run={row[1]} PR={row[2]:.3f} SR={row[3]}")

    summarize(raw_path, args.out)


if __name__ == "__main__":
    main()
