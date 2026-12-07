"""
README용 결과 이미지 -- backtest_trend_regime_064350.py 산출물(data/trend_regime_*.csv)을 읽어서 그림.

사용법 (레포 루트에서):
    python src/plot_trend_regime_064350.py

산출물:
    docs/images/trend_regime_net_return_by_seed_064350.png   seed별 순수익 BASE vs BASE+TREND vs B&H (G1, G2)
    docs/images/trend_regime_equity_064350.png               seed=42 누적수익 곡선 vs B&H
    docs/images/trend_regime_by_regime_064350.png            진입 국면(상승/하락)별 승률·평균수익
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest_trend_regime_064350 import TREND_DATASET_PATH, VERDICT_THRESHOLD, SEEDS

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMG_DIR = ROOT / "docs" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {"BASE": "#888780", "BASE+TREND": "#534AB7"}


def plot_net_return_by_seed(gates: pd.DataFrame, path: Path):
    bh = gates["bh_return"].iloc[0]
    x = np.arange(len(SEEDS))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, arm in enumerate(["BASE", "BASE+TREND"]):
        vals = gates[gates["arm"] == arm].set_index("seed").loc[SEEDS, "net_return"] * 100
        ax.bar(x + (k - 0.5) * w, vals, w, label=arm, color=COLORS[arm])
    ax.axhline(bh * 100, color="#D85A30", ls="--", lw=1.2, label=f"Buy & Hold ({bh:+.0%})")
    ax.set_xticks(x, [f"seed {s}" for s in SEEDS])
    ax.set_ylabel("net return (%)")
    ax.set_title(f"064350 net return by seed, threshold={VERDICT_THRESHOLD}", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_equity(trades: pd.DataFrame, df: pd.DataFrame, path: Path, seed: int = 42):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bh = df["Close"] / df["Close"].iloc[0]
    ax.plot(bh.index, bh.values, color="#D85A30", lw=1, alpha=0.8, label="Buy & Hold")
    for arm in ["BASE", "BASE+TREND"]:
        t = trades[(trades["arm"] == arm) & (trades["seed"] == seed)].sort_values("entry_date")
        if t.empty:
            continue
        eq = (1 + t["net_return"]).cumprod()
        ax.step(t["entry_date"], eq.values, where="post", lw=1.8, color=COLORS[arm], label=arm)
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (log)")
    ax.set_title(f"064350 cumulative return, seed={seed}, threshold={VERDICT_THRESHOLD}", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_by_regime(trades: pd.DataFrame, path: Path):
    g = trades.groupby(["regime", "arm"]).agg(
        n=("net_return", "size"),
        win_rate=("net_return", lambda r: (r > 0).mean()),
        mean_ret=("net_return", "mean"),
    )
    regimes = [r for r in ["up", "down"] if r in g.index.get_level_values(0)]
    x = np.arange(len(regimes))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, label, scale in [(axes[0], "win_rate", "win rate (%)", 100),
                                  (axes[1], "mean_ret", "mean net return per trade (%)", 100)]:
        for k, arm in enumerate(["BASE", "BASE+TREND"]):
            vals = [g.loc[(r, arm), col] * scale if (r, arm) in g.index else np.nan for r in regimes]
            ns = [g.loc[(r, arm), "n"] if (r, arm) in g.index else 0 for r in regimes]
            bars = ax.bar(x + (k - 0.5) * w, vals, w, color=COLORS[arm], label=arm)
            for b, n in zip(bars, ns):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"n={n}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, [f"{r}trend at entry" for r in regimes])
        ax.set_ylabel(label)
        ax.axhline(0, color="gray", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes:
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0), hi * 1.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"064350 trades by entry regime (5 seeds pooled, threshold={VERDICT_THRESHOLD})", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    gates = pd.read_csv(DATA_DIR / "trend_regime_gates_064350.csv")
    trades = pd.read_csv(DATA_DIR / "trend_regime_trades_064350.csv", parse_dates=["entry_date"])
    df = pd.read_csv(TREND_DATASET_PATH, index_col=0, parse_dates=True).sort_index()

    plot_net_return_by_seed(gates, IMG_DIR / "trend_regime_net_return_by_seed_064350.png")
    plot_equity(trades, df, IMG_DIR / "trend_regime_equity_064350.png")
    plot_by_regime(trades, IMG_DIR / "trend_regime_by_regime_064350.png")
    print("저장 완료: docs/images/trend_regime_*.png")