"""
README용 그래프 생성: 현재 후보 모델 (064350 현대로템, BASE 전용 triple-barrier,
pt_sl=(2,1), num_days=30, threshold=0.60)

backtest_num_days30_064350.py의 함수를 그대로 재사용해서 같은 조건으로 거래를
재생성하고, 아래 3가지를 만든다.

1. docs/images/production_equity_064350.png
   5개 시드 누적 수익 곡선 + Buy & Hold (로그 스케일)
2. docs/images/production_yearly_064350.png
   연도별 수익률 (전략 5-seed 평균 vs Buy & Hold) -- 국면 집중도 확인용
3. 콘솔 요약 표 -- README 숫자 채울 때 이 출력을 그대로 복사해서 전달

실행 (레포 루트에서):
    python src/plot_production_064350.py

전제:
    data/064350_features_triple_barrier_pt2sl1_nd30_hl_base.csv
    (없으면 backtest_num_days30_064350.py와 같은 방식으로 자동 생성)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from backtest_num_days30_064350 import (
    SEEDS,
    build_and_save_dataset,
    buy_and_hold_return,
    generate_trades,
)

THRESHOLD = 0.60
OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"

# ---------------------------------------------------------------
# 한글 폰트
# ---------------------------------------------------------------
for font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
    if any(font in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False

STRATEGY_COLOR = "#2F6FDE"
BH_COLOR = "#222222"


def add_exit_dates(df: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """진입일 + 보유 행 수로 청산일을 계산 (수익은 청산일에 실현된 것으로 표시)."""
    trades = trades.copy()
    positions = df.index.get_indexer(trades["entry_date"])
    exit_pos = np.minimum(positions + trades["holding_rows"].to_numpy(), len(df) - 1)
    trades["exit_date"] = df.index[exit_pos]
    return trades


def equity_curve(df: pd.DataFrame, trades: pd.DataFrame) -> pd.Series:
    """거래가 끝날 때마다 자산이 (1 + net_return)배가 되는 계단형 곡선 (시작 = 1.0)."""
    growth = (1 + trades.set_index("exit_date")["net_return"]).groupby(level=0).prod()
    curve = growth.cumprod().reindex(df.index).ffill().fillna(1.0)
    return curve


def plot_equity(df: pd.DataFrame, curves: dict, bh_total: float) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)

    for i, (seed, curve) in enumerate(curves.items()):
        ax.plot(curve.index, curve.values, color=STRATEGY_COLOR, alpha=0.35, linewidth=1.2,
                label="전략 (5개 시드)" if i == 0 else None)
    mean_curve = pd.concat(curves.values(), axis=1).mean(axis=1)
    ax.plot(mean_curve.index, mean_curve.values, color=STRATEGY_COLOR, linewidth=2.4,
            label="전략 (5-seed 평균)")

    bh_curve = df["Close"] / df["Close"].iloc[0]
    ax.plot(bh_curve.index, bh_curve.values, color=BH_COLOR, linewidth=1.6, linestyle="--",
            label=f"Buy & Hold ({bh_total:+.0%})")

    ax.set_yscale("log")
    ax.set_ylabel("자산 배수 (시작 = 1, 로그 스케일)")
    ax.set_title(
        "현대로템 BASE 전용 Triple-barrier — 누적 수익 (거래비용 0.2% 반영, threshold=0.60)",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    ax.grid(alpha=0.25, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, 0.01,
             "※ Walk-forward(train 300 / test 60 / embargo 30) 테스트 구간의 거래만 집계. "
             "D+1 종가 체결, High/Low 장중 터치로 청산 판정.",
             fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    out = OUT_DIR / "production_equity_064350.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_yearly(df: pd.DataFrame, all_trades: dict) -> tuple[Path, pd.DataFrame]:
    # 전략: 시드별 연도 수익률(청산일 기준) -> 5-seed 평균
    per_seed = []
    for seed, trades in all_trades.items():
        yearly = trades.groupby(trades["exit_date"].dt.year)["net_return"].apply(
            lambda r: (1 + r).prod() - 1
        )
        per_seed.append(yearly.rename(seed))
    strat = pd.concat(per_seed, axis=1).fillna(0.0)

    # Buy & Hold: 연도별 수익률 (첫 거래 연도부터)
    close = df["Close"]
    bh = close.groupby(close.index.year).agg(lambda s: s.iloc[-1] / s.iloc[0] - 1)
    bh = bh.loc[bh.index >= strat.index.min()]

    years = sorted(set(strat.index) | set(bh.index))
    table = pd.DataFrame({
        "strategy_mean": strat.mean(axis=1).reindex(years),
        "strategy_min": strat.min(axis=1).reindex(years),
        "strategy_max": strat.max(axis=1).reindex(years),
        "buy_and_hold": bh.reindex(years),
    })

    x = np.arange(len(years))
    width = 0.4
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    mean = table["strategy_mean"].fillna(0).to_numpy() * 100
    err_low = mean - table["strategy_min"].fillna(0).to_numpy() * 100
    err_high = table["strategy_max"].fillna(0).to_numpy() * 100 - mean
    ax.bar(x - width / 2, mean, width, color=STRATEGY_COLOR, label="전략 (5-seed 평균, 막대 = 시드 최소~최대)",
           yerr=[err_low, err_high], capsize=3, error_kw={"elinewidth": 0.8, "alpha": 0.6})
    ax.bar(x + width / 2, table["buy_and_hold"].fillna(0).to_numpy() * 100, width,
           color="#9AA5B1", label="Buy & Hold")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_ylabel("연도별 수익률 (%)")
    ax.set_title("연도별 수익률 — 특정 한 해에 수익이 몰려 있지 않은가?",
                 fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()

    out = OUT_DIR / "production_yearly_064350.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out, table


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = build_and_save_dataset()
    bh_total = buy_and_hold_return(df)

    all_trades, curves, rows = {}, {}, []
    for seed in SEEDS:
        trades = add_exit_dates(df, generate_trades(df, THRESHOLD, seed))
        all_trades[seed] = trades
        curves[seed] = equity_curve(df, trades)
        total = (1 + trades["net_return"]).prod() - 1
        rows.append({
            "seed": seed,
            "n_trades": len(trades),
            "net_total_return": round(total, 4),
            "win_rate": round((trades["net_return"] > 0).mean(), 4),
            "beats_bh": total > bh_total,
        })

    equity_path = plot_equity(df, curves, bh_total)
    yearly_path, yearly_table = plot_yearly(df, all_trades)

    print("\n" + "=" * 60)
    print("README에 붙여줄 결과 (이 아래 전부 복사해서 전달)")
    print("=" * 60)
    print(f"데이터 기간: {df.index.min().date()} ~ {df.index.max().date()} ({len(df)}행)")
    print(f"첫 거래 ~ 마지막 거래: "
          f"{min(t['entry_date'].min() for t in all_trades.values()).date()} ~ "
          f"{max(t['exit_date'].max() for t in all_trades.values()).date()}")
    print(f"Buy & Hold (전체 기간): {bh_total:+.2%}")
    print(f"\n[threshold={THRESHOLD} 시드별 결과]")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n[연도별 수익률]")
    print((yearly_table * 100).round(1).to_string())
    print(f"\n저장 완료:\n  {equity_path}\n  {yearly_path}")