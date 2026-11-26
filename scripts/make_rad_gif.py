"""D_RaD が個体を選択しながら多様性を計算していく様子を GIF にする.

選択済み個体を中心とする円 (半径 r) を少しずつ小さくしていき,
すべての円の外側にある個体が現れた瞬間 (= 選択済み個体への最小距離が r と一致した瞬間)
にその個体を選択し, 加算された距離を表示して約1秒停止する.

使い方:
    python scripts/make_rad_gif.py [出力パス]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from niching_gdm.gdm import radius_diversity

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/images/rad-selection.gif")

FRAME_MS = 70          # 円が縮む間の1フレームの表示時間
PAUSE_MS = 1000        # 個体を選択したときの停止時間
SEC_PER_EFOLD = 2.4    # 半径が 1/e になるまでの秒数 (半径は対数スケールで縮小)

COLOR_POINT = "#1f77b4"
COLOR_SELECTED = "#ff7f0e"
COLOR_NEW = "#d62728"
COLOR_CIRCLE = "#1f3fbf"
COLOR_EDGE = "#7f7f7f"


def make_population(seed: int = 107) -> np.ndarray:
    """2次元平面上に複数の部分集団を持つ母集団を作る."""
    rng = np.random.default_rng(seed)
    clusters = [
        ((-4.5, 3.5), 1.1, 7),
        ((-2.5, -3.5), 1.0, 6),
        ((4.0, -1.8), 1.0, 6),
        ((3.2, 4.2), 0.8, 5),
    ]
    pts = []
    for c, rad, n in clusters:
        # 円盤内に一様に配置 (外れ値が出ないように)
        theta = rng.uniform(0, 2 * np.pi, n)
        rr = rad * np.sqrt(rng.uniform(0, 1, n))
        pts.append(np.c_[c[0] + rr * np.cos(theta), c[1] + rr * np.sin(theta)])
    return np.vstack(pts)


def rad_selection(pop: np.ndarray):
    """radius_diversity と同じ手順で選択順, 加算距離, 最近傍の選択済み個体を返す."""
    dist = cdist(pop, pop)
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    order = [i, j]
    sigmas = [0.0, dist[i, j]]
    partners = [None, i]
    unselected = [k for k in range(len(pop)) if k not in (i, j)]
    while unselected:
        sub = dist[np.ix_(unselected, order)]
        mins = sub.min(axis=1)
        a = int(np.argmax(mins))
        k = unselected.pop(a)
        partners.append(order[int(np.argmin(sub[a]))])
        order.append(k)
        sigmas.append(float(mins[a]))
    return order, sigmas, partners


def main():
    pop = make_population()
    order, sigmas, partners = rad_selection(pop)
    assert np.isclose(sum(sigmas), radius_diversity(pop))

    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    frames: list[tuple[Image.Image, int]] = []

    def render(n_sel: int, r: float | None, new: int | None, duration: int):
        """n_sel 個選択済みの状態を描画. new が指定されたら新規選択個体を強調."""
        ax.clear()
        ax.set_xlim(-8, 8)
        ax.set_ylim(-8, 8)
        ax.set_aspect("equal")
        ax.set_xlabel("d1")
        ax.set_ylabel("d2")
        ax.grid(alpha=0.2)

        sel = order[:n_sel]
        # これまでに多様性へ加算された距離
        for s in range(1, n_sel):
            if s == new:
                continue
            a, b = order[s], partners[s]
            ax.plot(*pop[[a, b]].T, color=COLOR_EDGE, lw=1, alpha=0.6, zorder=1)

        ax.scatter(*pop.T, s=22, color=COLOR_POINT, zorder=2)

        if r is not None:
            for k in sel:
                ax.add_patch(plt.Circle(pop[k], r, fill=False, color=COLOR_CIRCLE,
                                        lw=1, alpha=0.8, zorder=3))

        others = [k for k in sel if new is None or k != order[new]]
        ax.scatter(*pop[others].T, s=60, marker="D", color=COLOR_SELECTED,
                   edgecolor="black", lw=0.6, zorder=4)

        if new is not None:
            a, b = order[new], partners[new]
            ax.plot(*pop[[a, b]].T, color=COLOR_NEW, lw=2.5, zorder=5)
            ax.scatter(*pop[a], s=160, marker="*", color=COLOR_NEW,
                       edgecolor="black", lw=0.6, zorder=6)
            mid = pop[[a, b]].mean(axis=0)
            ax.annotate(f"+{sigmas[new]:.2f}", mid, xytext=(6, 6),
                        textcoords="offset points", color=COLOR_NEW,
                        fontsize=12, fontweight="bold", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLOR_NEW, alpha=0.9))

        total = sum(sigmas[:n_sel]) if n_sel else 0.0
        ax.text(0.98, 0.98, f"$D_{{RaD}}$ = {total:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=14, zorder=8,
                bbox=dict(boxstyle="round", fc="white", ec="black", alpha=0.9))
        ax.text(0.02, 0.98, f"selected: {n_sel}/{len(pop)}" + (f"\nr = {r:.2f}" if r else ""),
                transform=ax.transAxes, ha="left", va="top", fontsize=10, zorder=8,
                bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))

        fig.tight_layout()
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(),
                               fig.canvas.buffer_rgba()).convert("RGB")
        frames.append((img, duration))

    # 初期状態
    render(0, None, None, PAUSE_MS)
    # 最も離れた2個体を選択
    render(1, None, None, PAUSE_MS // 2)
    render(2, sigmas[1], 1, PAUSE_MS)

    # 円を縮めながら選択していく
    for s in range(2, len(order)):
        r_from, r_to = sigmas[s - 1], sigmas[s]
        if r_to < r_from:
            secs = np.log(r_from / r_to) * SEC_PER_EFOLD
            n = max(2, int(round(secs * 1000 / FRAME_MS)))
            for r in np.exp(np.linspace(np.log(r_from), np.log(r_to), n + 1)[1:-1]):
                render(s, r, None, FRAME_MS)
        render(s + 1, r_to, s, PAUSE_MS)

    # 最終状態
    render(len(order), None, None, 3000)
    plt.close(fig)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    imgs = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for f, _ in frames]
    imgs[0].save(OUT, save_all=True, append_images=imgs[1:],
                 duration=[d for _, d in frames], loop=0, optimize=True)
    total_s = sum(d for _, d in frames) / 1000
    print(f"saved {OUT} ({len(frames)} frames, {total_s:.1f}s, D_RaD={sum(sigmas):.3f})")


if __name__ == "__main__":
    main()
