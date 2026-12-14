# マルチモーダル最適化アルゴリズムに関する研究

> 探索空間上での部分集団の多様性を維持したニッチング差分進化の研究
> (筑波大学大学院 システム情報工学研究群 修士論文, 2025)

複数の最適解を同時に求めるマルチモーダル最適化のための、

1. **多様性指標 D<sub>RaD</sub>(Radius Diversity)** — 解集団の偏り具合(多様性)を評価する指標
2. **ニッチングアルゴリズム RaDE** — D<sub>RaD</sub> のアルゴリズムを活用した差分進化

の実装と実験コードです。

---

## 特徴

1. **既存の指標の弱点を解消**：従来の指標(D<sub>PW</sub>, D<sub>MST</sub>, D<sub>L</sub>)が正しく多様性を判定できていない母集団ケースにおいて、D<sub>RaD</sub>は正しく多様性を測定している。
2. **CEC2013 ベンチマーク全20関数で評価**：既存の高性能手法 NBNC-PSO-ES と比較し、Wilcoxon 順位和検定(有意水準 0.05)で **8関数で有意に優れており、12関数で同等、劣る関数はなかった**。

---

## 背景
### 1. 多様性指標について
　進化計算では、複数の解候補(解集団)を保持しながら探索を行います。一般に、探索の初期段階では解が探索空間上に広く分布している(＝多様性が高い)状態から始まり、終盤にかけて解集団が特定の領域に収束していく(＝多様性が低い)状態へと推移します。そのため、設計変数空間における解集団の多様性を測ることで、探索の進行状況を定量的に把握できます。ただし、解集団は最適解だけでなく局所最適解に収束することもあり(早期収束)、評価値の推移だけでは両者を区別することは困難です。多様性指標は、こうした**収束状態の判定**や、多様性の低下に応じて探索の挙動を調整する**アルゴリズムの設計(適応的なパラメータ制御など)** に活用されます。  
　また、多様性指標は**得られた解の評価**にも役立ちます。現実の最適化問題では、一定の評価値を満たす良好な解をできるだけ多く得たい場合があります。特に、評価値の山が複数存在する多峰性の問題では、同じ山から似た解を複数見つけるよりも、異なる山から性質の異なる解を見つけることが望まれます。これにより、意思決定者に複数の選択肢を提示でき、モデル化しきれない制約や条件の変化にも対応しやすくなるためです。このような観点から得られた解集合を評価するには、解の数だけでなく、設計変数空間上での解の多様性を確認する必要があり、ここで多様性指標が活用されます。  
　従来の多様性指標(D<sub>PW</sub>, D<sub>MST</sub>, D<sub>L</sub>)には、解集団が複数の小集団に分かれている場合に、多様性を適切に評価できないという問題がありました。提案手法 D<sub>RaD</sub> は、この問題を解決しています。

### 2. ニッチングアルゴリズムについて
　複数の最適解をできるだけ多く発見することを目的とする最適化問題を、マルチモーダル最適化問題(多峰性最適化問題)と呼びます。この問題を進化計算で解く場合、**ニッチング**と呼ばれる手法が広く用いられます。代表的な方法では、解集団をいくつかの小集団(ニッチ)に分割し、各ニッチ内で探索を行うことで、複数の最適解を並行して探索します。  
　代表的なニッチング手法である Nearest Better Clustering (NBC) は、各個体を「自身より評価値の良い最も近い個体」と結び付けることでニッチを作成します。このように解の位置と評価値の両方を用いるため、急峻で狭い山の個体が、評価値の高い別の山の個体と結び付けられてしまい、その山の最適解を見落とすことがありました。  
　そこで本研究では、多様性指標 D<sub>RaD</sub> の個体選択規則をニッチの作成に応用しました。この方法では個体の位置情報のみを用いてニッチを作成するため、評価値の高い山に影響されずにニッチを分けることができます。

---

## 手法

### 1. 多様性指標 D<sub>RaD</sub>

D<sub>RaD</sub>は解集団から解を選択していくことで多様性を計算します。具体的には、未選択の個体の中から「すでに選択済みの個体への最小距離が最大となる個体」を順に選び、そのときの最小距離を足し合わせた値を多様性とします。

```
1. 互いに最も離れた2個体を選び、その距離を加算
2. 未選択の個体のうち、選択済み個体への最小距離が最大の個体 k を選ぶ
3. その最小距離 d_radius(k) を加算
4. すべての個体を選ぶまで 2–3 を繰り返す
```

上記の手順は、「すでに選択された個体の周辺に巨大な円を描き、それらの半径を徐々に縮小したときに**すべての円の外側に出た個体**を順次選択していく」と解釈できます。2次元の探索空間上に4つの小集団があるケースにおいて、個体が選択されていく様子を以下のアニメーションに示します。
![overview](docs/images/rad-selection.gif)

アニメーションを確認すると、各小集団の代表解が1つずつ最初に選択されていき、後半ではその代表解の周辺の解が選択されていきます。つまり**代表解が多様性の値に大きく影響する**のに対して、代表解の周りの個体の影響は小さくなります。そのため、小集団の「数」と「広がり」を正しく反映できます。

- 計算量：O(NP²·D)、メモリ O(NP²)(NP: 母集団サイズ, D: 次元)
  - 距離行列の計算に O(NP²·D)、選択ループに O(NP²) かかります。ループでは各未選択個体の「選択済み集合への最小距離」を保持し、個体を1つ選ぶたびにその個体との距離だけで更新しています。

### 2. ニッチングアルゴリズム RaDE

```mermaid
flowchart TD
    A[母集団を探索範囲で正規化] --> B[D_RaD で N 個の代表解を選択]
    B --> C[各個体を最も近い代表解に接続してニッチを形成]
    C --> D[ニッチの統合・個体数のバランス調整]
    D --> E{探索の前半?}
    E -- 前半 --> F[DE/rand/1 + クラウディング<br/>大域的探索]
    E -- 後半 --> G[DE/current-to-pbest/1<br/>局所的な搾取]
    F --> H[有望解に局所探索<br/>個体ごとに探索範囲を調整]
    G --> H
    H --> I[最適解の評価値を推定<br/>収束したニッチはアーカイブして削除]
    I --> B
```

主な工夫：

| 要素 | 内容 |
|---|---|
| D<sub>RaD</sub> ベースクラスタリング | 毎世代、D<sub>RaD</sub> の選択順で代表解を決め、ニッチを形成。後半は評価値が閾値 f<sub>thresh</sub> 未満の個体を除いてから形成 |
| 探索と搾取の切り替え | 前半は rand/1 + クラウディング、後半は current-to-pbest/1(p = 0.25) |
| 適応的な局所探索 | 正規化空間でガウス分布に基づく局所探索。標準偏差を個体ごとに継承・調整し、ランドスケープの異なる複数の最適解に対応 |
| 評価値推定とアーカイブ | 最良評価値の変化が十分小さい状態が続いたら収束と判定し、解を保存してそのニッチを終了。無駄な評価回数を削減 |

---

## 実験結果
### 1. 多様性指標 D<sub>RaD</sub> の評価
2次元の探索空間で4種類の実験を行い、既存の指標(Pairwise, MST, L-diversity)と比較しました。各実験の詳しい設定・結果の図・解釈は [`experiments/gdm_demo.ipynb`](experiments/gdm_demo.ipynb) にまとめています。

| 実験 | 確認すること |
|---|---|
| A | 個体数の偏り・最適解の数・最適解間の距離が変わったとき、多様性を正しく評価できるか |
| B | 個体を1つ追加したときに多様性が増加するか |
| C | 探索が進み母集団が収束していく過程を捉えられるか |
| D | 部分集団の数とサンプリング範囲に応じて多様性が増加するか |

#### 実験総評

〇：要件を満たす / △：一部満たす / ×：満たさない

| 指標 | 実験A | 実験B | 実験C | 実験D |
|---|---|---|---|---|
| Pairwise | × | × | × | × |
| MST | △ | × | 〇 | △ |
| L-diversity | △ | △ | 〇 | 〇 |
| Radius Diversity(提案) | 〇 | 〇 | 〇 | 〇 |

既存の指標はいずれかの実験で要件を満たせず、特に Pairwise は個体数の偏りや個体の追加によって直観に反する値を示しました。Radius Diversity は4つの実験すべてで要件を満たし、部分集団の数と広がりに応じて多様性を正しく評価できることを確認しました。

### 2. ニッチングアルゴリズム RaDEの評価
**設定**：CEC2013 マルチモーダル最適化ベンチマーク(20関数)、各関数50試行、精度 1.0×10⁻⁵

- **PR(Peak Ratio)**：大域的最適解のうち発見できた解の割合の平均
- **SR(Success Rate)**：すべての大域的最適解を発見できた試行の割合
- 記号：(+) RaDE が有意に優れている / (=) 有意差なし / (−) RaDE が有意に劣る(Wilcoxon 順位和検定, α = 0.05)

| # | 関数 | RaDE PR | RaDE SR | NBNC-PSO-ES PR | NBNC-PSO-ES SR |
|---:|---|---:|---:|---:|---:|
| 1 | F1 (1D) | **1.000** | 1.000 | **1.000** (=) | 1.000 |
| 2 | F2 (1D) | **1.000** | 1.000 | **1.000** (=) | 1.000 |
| 3 | F3 (1D) | **1.000** | 1.000 | **1.000** (=) | 1.000 |
| 4 | F4 (2D) | **1.000** | 1.000 | **1.000** (=) | 1.000 |
| 5 | F5 (2D) | **1.000** | 1.000 | **1.000** (=) | 1.000 |
| 6 | F6 (2D) | **1.000** | 1.000 | 0.000 (+) | 0.000 |
| 7 | F7 (2D) | **0.998** | 0.940 | 0.965 (+) | 0.120 |
| 8 | F6 (3D) | **0.883** | 0.000 | 0.807 (+) | 0.000 |
| 9 | F7 (3D) | **0.754** | 0.000 | 0.537 (+) | 0.000 |
| 10 | F8 (2D) | **1.000** | 1.000 | **1.000** (=) | 1.000 |
| 11 | CF1 (2D) | **1.000** | 1.000 | **1.000** (=) | 1.000 |
| 12 | CF2 (2D) | 0.998 | 0.980 | **1.000** (=) | 1.000 |
| 13 | CF3 (2D) | **1.000** | 1.000 | **1.000** (=) | 1.000 |
| 14 | CF3 (3D) | **0.987** | 0.920 | 0.845 (+) | 0.100 |
| 15 | CF4 (3D) | **0.750** | 0.000 | 0.728 (+) | 0.000 |
| 16 | CF3 (5D) | **0.767** | 0.000 | 0.723 (+) | 0.000 |
| 17 | CF4 (5D) | 0.698 | 0.000 | **0.710** (=) | 0.000 |
| 18 | CF3 (10D) | **0.667** | 0.000 | **0.667** (=) | 0.000 |
| 19 | CF4 (10D) | **0.625** | 0.000 | 0.540 (+) | 0.000 |
| 20 | CF4 (20D) | 0.475 | 0.000 | **0.480** (=) | 0.000 |
| | **+ / = / −** | | | **8 / 12 / 0** | |

NBNC-PSO-ES は [公開実装](https://github.com/bonsur-ustc/NBNC-PSO-ES) を使用しています。

### 主なパラメータ

| パラメータ | 値 | 説明 |
|---|---|---|
| NP | 500 | 全体の母集団サイズ |
| N<sub>init</sub> | 25 | ニッチ数 |
| num | 20 | ニッチの最大母集団サイズ |
| CR / F | 0.5 / 0.9 | 交差確率 / スケーリング係数 |
| p | 0.25 | current-to-pbest/1 のパラメータ |
| k | 4 | f<sub>thresh</sub> の変化を制御 |
| mnd | D/60 | 別の最適解とみなす最小距離(L1距離) |
| h | MaxFES/10000 | 停滞判定の閾値 |

---

## 限界と今後の課題
### 1. 多様性指標 D<sub>RaD</sub>
- **評価範囲**：検証実験は2次元のみ。3次元以上での挙動は未確認

### 2. ニッチングアルゴリズムRaDE
- **評価範囲**：CEC2013 以外のベンチマークでも検証が必要。
- **高次元での性能**：3次元以上では全最適解の発見が難しくなる。ニッチ数を次元によらず25に固定していることが一因と考えられ、次元に応じた調整を検討する必要がある。
- **パラメータ依存**：ニッチ形成のパラメータ k, mnd が性能に影響する。探索中の自動調整、またはこれらを使わないアルゴリズムが今後の課題。
- **各工夫の効果を定量化**：RaDE に導入した各工夫が性能向上にどの程度寄与しているかは未検証。今後はアブレーション実験により、個々の工夫の効果を定量的に明らかにする必要がある。



---
## インストール
Python 3.11 以上が必要です。

```bash
git clone https://github.com/ytkbys/niching-gdm-master-research.git
cd niching-gdm-master-research
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## 使い方

### 多様性指標を計算する
```python
import numpy as np
from niching_gdm.gdm import (
    pairwise_diversity, mst_diversity, l_diversity, radius_diversity,
)

pop = np.random.default_rng(0).random((50,2))

print(radius_diversity(pop))
print(l_diversity(pop, [1,1], [0,0]))  # L-diversity は探索範囲(上限・下限)を指定
```

### CEC2013 ベンチマークで評価する
`src/niching_gdm/benchmarks/cec2013/` は最大化問題のため、そのままRaDEに渡せます。

```python
import numpy as np
from niching_gdm.benchmarks.cec2013.cec2013 import CEC2013, how_many_goptima
from niching_gdm.rade import RaDE

f = CEC2013(4) # CEC2013 の関数4
D = f.get_dimension()
ub = np.array([f.get_ubound(k) for k in range(D)])
lb = np.array([f.get_lbound(k) for k in range(D)])
algo = RaDE(f, D, f.get_maxfes(), ub, lb, M = 200, N = 25) # M:母集団サイズ, N:ニッチ数
algo.optimize()

if algo.solution_archive == []:
    pop = algo.population
else:
    pop = np.vstack((np.array(algo.solution_archive), algo.population))

count, _ = how_many_goptima(pop, f, 1e-5)
print(f"{count} / {f.get_no_goptima()}個の大域的最適解を発見")
```

実験の設定(関数 1〜20 × 各50回 = 1000回)で実行する場合は、次のコマンドを使います。

```bash
python experiments/run_rade_cec.py
```

- 評価指標は Peak Ratio と Success Rate で、精度 ε = 1e-5 で計算します。
- 報告解は、解アーカイブと最終世代の母集団です。
- 結果は `res_cec_raw.csv`(1回ごとの結果)と `res_cec_by_func.csv`(関数ごとの集計)に出力されます。途中で中断しても同じコマンドで再開できます。
- 一部だけ実行する場合は `--funcs 1 2 --runs 10 --processes 4` のように指定します。出力ファイル名の先頭は `--out` で変更でき、`--dry-run` でタスク数のみ確認できます。

### GECCO2025 ベンチマークで評価する
`src/niching_gdm/benchmarks/gecco2025/` は最小化問題のため、`GECCO2025Problem` アダプターが符号を反転して RaDEに渡します。

```python
import numpy as np
from niching_gdm.benchmarks.gecco2025.adapter import GECCO2025Problem, score_solutions
from niching_gdm.rade import RaDE

f = GECCO2025Problem(pid=1, ins_no=1, dim=2)  # 問題ID, インスタンス番号, 次元
lb, ub = f.get_bounds()
algo = RaDE(f, f.get_dimension(), f.get_maxfes(), ub, lb, M=500, N=25)
algo.optimize()

# 報告解 = 解アーカイブ + 終了時の各ニッチの代表解
sols = np.array([*algo.solution_archive, *algo.seeds]).reshape(-1, f.get_dimension())
pr, precision, f1, n = score_solutions(sols, f, 1e-5)  # 閾値 ε = 1e-5
print(f"PR={pr:.3f}, F1={f1:.3f}")
```

コンペ設定(PID 1〜16 × 次元 2, 5, 10, 20 × インスタンス 1〜15、各1回 = 960回)で実行する場合は、次のコマンドを使います。

```bash
python experiments/run_rade_gecco.py
```

- 評価指標は Peak Ratio と Static F1-score で、閾値 ε = 1e-1〜1e-5 の5通りについて計算します。Score は 960回 × 2指標 × 5閾値 の平均です。
- 報告解は、解アーカイブと終了時の各ニッチの代表解です。
- 大域解の発見判定は「目的関数値が最適値から ε 以内、かつ大域解からの距離がニッチ半径(`nichRad`)未満」で、本リポジトリで実装したものです。公式の評価コードとは異なる可能性があります。
- 結果は `res_gecco_raw.csv`(1回ごとの結果)と `res_gecco_by_dim.csv` / `res_gecco_by_pid.csv`(集計)に出力されます。途中で中断しても同じコマンドで再開できます。
- 一部だけ実行する場合は `--pids 1 --pins 1 --dims 2 --processes 4` のように指定します。出力ファイル名の先頭は `--out` で変更でき、`--dry-run` でタスク数のみ確認できます。

## ディレクトリ構成

```
.
├── src/niching_gdm/
│   ├── gdm/          # 多様性指標 (Pairwise / MST / L-diversity / Radius Diversity)
│   ├── rade/         # ニッチングアルゴリズム RaDE
│   └── benchmarks/
│       ├── cec2013/    # CEC2013 ベンチマーク(第三者製、BSDライセンス)
│       └── gecco2025/  # GECCO2025 ベンチマーク(第三者製、CC BY-SA 4.0)+ RaDE用アダプター
├── experiments/      # 実験スクリプトとノートブック
├── tests/            # pytest
├── scripts/          # ノートブックの図の書き出しなど
└── docs/             # README用の画像
```

## テスト
```bash
pytest
```

## ライセンス

本リポジトリ独自のコードは MIT License です(`LICENSE`)。ただし以下のディレクトリは第三者製であり、それぞれのライセンスに従います。詳細は `LICENSE` の末尾にも記載しています。

| ディレクトリ | 由来 | ライセンス |
|---|---|---|
| `src/niching_gdm/benchmarks/cec2013/` | [CEC2013 Niching Benchmark](https://github.com/mikeagn/CEC2013)(Epitropakis, Li, Engelbrecht) | BSD 2-Clause |
| `src/niching_gdm/benchmarks/gecco2025/` | [GECCO 2025 マルチモーダル最適化ベンチマーク](https://drive.google.com/file/d/1dOeUoH5Wpw2Hk_F8F1V_efPBr0q4I0R1/view)(Ali Ahrari) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

`cec2013/` は、`src/` 構成のパッケージとして利用できるよう、以下を変更しています(アルゴリズムとベンチマークの定義は未変更)。
- `CF1.py`〜`CF4.py`、`cec2013.py`: `from cec2013.xxx import *` の絶対 import を相対 import(`from .xxx import *`)に変更
- `CF1.py`〜`CF4.py`: データファイル(`optima.dat`、CF3/CF4 の回転行列)を、実行ディレクトリ基準ではなくモジュールファイル基準で参照するよう変更
- `cec2013.py`: `how_many_goptima()` で `evaluate()` の戻り値を `float` に変換(NumPy 2.x 対応)

`gecco2025/` のうち `ProblemMM.py` は、パッケージとして利用できるよう import 文とデータファイルの参照パスを変更しています(アルゴリズムは未変更)。また `adapter.py` は本リポジトリで追加したファイルです。CC BY-SA 4.0 の継承条項により、`gecco2025/` 内の改変物は同ライセンスで配布されます。


## 論文・発表

- A. Mascarenhas, **Y. Kobayashi**, C. Aranha, "Novel Genotypic Diversity Metrics for Real-coded Optimization on Multi-modal Problems," *2024 IEEE Congress on Evolutionary Computation (CEC)*, pp. 1–8, 2024.(D<sub>RaD</sub> の提案と発表)
- T. Fukase, **Y. Kobayashi**, C. Aranha, "Extending Lexicase DE for a Multi-Niche Constraint Satisfaction Industrial Design Problem," *2024 IEEE Congress on Evolutionary Computation (CEC)*, pp. 1–7, 2024.(産業設計問題への応用)
- 小林 優太, A. V. S. Mascarenhas, C. Aranha, 「マルチモーダル連続値最適化のための多様性指標の提案」, 第25回 進化計算学会研究会, 2024.


## Author

小林 優太(Yuta Kobayashi)  
指導教員：Claus Aranha 准教授(筑波大学 進化計算研究室)
