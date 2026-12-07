"""
README용 결과 이미지 -- KOSPI200 풀링 실험 (backtest_trend_regime_kospi200.py 산출물을 읽음)

사용법 (레포 루트에서):
    python src/plot_trend_regime_kospi200.py

산출물:
    docs/images/trend_kospi200_return_by_seed.png   seed별 포트폴리오 총수익 vs KOSPI200 (G1, G2)
    docs/images/trend_kospi200_equity.png           seed=42 실현손익 기준 누적 곡선 vs KOSPI200
    docs/images/trend_kospi200_by_regime.png        진입 국면별 승률·건당 수익 (H1)
    docs/images/trend_kospi200_gates.png            관문별 통과 seed 수 (BASE+TREND)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest_trend_regime_kospi200 import SEEDS, N_SLOTS, THRESHOLD, GATE_COLS
from dataguide_loader import load_indices

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMG_DIR = ROOT / "docs" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {"BASE": "#888780", "BASE+TREND": "#534AB7"}
BENCH_COLOR = "#D85A30"
ARMS = ["BASE", "BASE+TREND"]


def _finish(fig, ax, path, legend=True):
    if legend:
        ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_return_by_seed(gates: pd.DataFrame, path: Path):
    bench = gates["bench_return"].iloc[0]
    x, w = np.arange(len(SEEDS)), 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, arm in enumerate(ARMS):
        vals = gates[gates["arm"] == arm].set_index("seed").loc[SEEDS, "total_return"] * 100
        ax.bar(x + (k - 0.5) * w, vals, w, color=COLORS[arm], label=arm)
    ax.axhline(bench * 100, color=BENCH_COLOR, ls="--", lw=1.2, label=f"KOSPI200 B&H ({bench:+.0%})")
    ax.set_xticks(x, [f"seed {s}" for s in SEEDS])
    ax.set_ylabel("portfolio total return (%)")
    ax.set_title(f"KOSPI200 pool, {N_SLOTS} slots, threshold={THRESHOLD}", fontsize=11)
    _finish(fig, ax, path)


def realized_equity(trades: pd.DataFrame) -> pd.Series:
    """청산 시점에 슬롯 자산을 갱신한 실현손익 기준 포트폴리오 가치 (보유 중 평가손익은 반영 안 함)."""
    slots = np.ones(N_SLOTS)
    t = trades.sort_values("touch_time")
    values = []
    for row in t.itertuples(index=False):
        slots[row.slot] *= 1 + row.net_return
        values.append((row.touch_time, slots.mean()))
    s = pd.Series(dict(values)).sort_index()
    return s[~s.index.duplicated(keep="last")]


def plot_equity(trades: pd.DataFrame, k200: pd.Series, path: Path, seed: int = 42):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    first = trades["date"].min()
    b = k200[k200.index >= first]
    ax.plot(b.index, b / b.iloc[0], color=BENCH_COLOR, lw=1, label="KOSPI200 B&H")
    for arm in ARMS:
        t = trades[(trades["arm"] == arm) & (trades["seed"] == seed)]
        if not t.empty:
            eq = realized_equity(t)
            ax.step(eq.index, eq.values, where="post", lw=1.8, color=COLORS[arm], label=arm)
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (log, realized)")
    ax.set_title(f"KOSPI200 pool cumulative return, seed={seed}", fontsize=11)
    _finish(fig, ax, path)


def plot_by_regime(trades: pd.DataFrame, path: Path):
    g = trades.groupby(["regime", "arm"]).agg(
        n=("net_return", "size"), win_rate=("net_return", lambda r: (r > 0).mean()),
        mean_ret=("net_return", "mean"),
    )
    regimes = [r for r in ["up", "down"] if r in g.index.get_level_values(0)]
    x, w = np.arange(len(regimes)), 0.38
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, label in [(axes[0], "win_rate", "win rate (%)"), (axes[1], "mean_ret", "mean net return per trade (%)")]:
        for k, arm in enumerate(ARMS):
            vals = [g.loc[(r, arm), col] * 100 if (r, arm) in g.index else np.nan for r in regimes]
            ns = [g.loc[(r, arm), "n"] if (r, arm) in g.index else 0 for r in regimes]
            bars = ax.bar(x + (k - 0.5) * w, vals, w, color=COLORS[arm], label=arm)
            for b, n in zip(bars, ns):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"n={n}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, [f"{r}trend at entry" for r in regimes])
        ax.set_ylabel(label)
        ax.axhline(0, color="gray", lw=0.6)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0), hi * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("H1: trades by entry regime (KOSPI200 pool, 5 seeds pooled)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gates(gates: pd.DataFrame, path: Path):
    g = gates[gates["arm"] == "BASE+TREND"]
    names = [n for n, _ in GATE_COLS]
    passed = [int(g[c].sum()) for _, c in GATE_COLS]
    colors = ["#1D9E75" if p == len(SEEDS) else "#D85A30" for p in passed]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.bar(names, passed, color=colors)
    for b, p in zip(bars, passed):
        ax.text(b.get_x() + b.get_width() / 2, p + 0.05, f"{p}/{len(SEEDS)}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, len(SEEDS) + 0.8)
    ax.set_ylabel("seeds passed")
    ax.set_title("BASE+TREND gates (green = 5/5)", fontsize=11)
    _finish(fig, ax, path, legend=False)


if __name__ == "__main__":
    gates = pd.read_csv(DATA_DIR / "trend_kospi200_gates.csv")
    trades = pd.read_csv(DATA_DIR / "trend_kospi200_trades.csv", parse_dates=["date", "touch_time"],
                         dtype={"ticker": str})
    k200 = load_indices()["kospi200"]

    plot_return_by_seed(gates, IMG_DIR / "trend_kospi200_return_by_seed.png")
    plot_equity(trades, k200, IMG_DIR / "trend_kospi200_equity.png")
    plot_by_regime(trades, IMG_DIR / "trend_kospi200_by_regime.png")
    plot_gates(gates, IMG_DIR / "trend_kospi200_gates.png")
    print("저장 완료: docs/images/trend_kospi200_*.png")