"""
[판정 스크립트] KOSPI200 시점별 풀링 -- BASE vs BASE+TREND, 슬롯 포트폴리오
(docs/prereg_trend_regime_kospi200.md)

날짜 기준 walk-forward로 OOS 확률을 만든 뒤, N=10 슬롯 포트폴리오로 시뮬레이션해서
G1~G5로 판정. 사전 지정 가설 H1(하락 추세 진입 개선)도 여기서 같이 계산.

슬롯 규칙 (사전등록 고정):
- 매일 D: D 시점 구성종목 중 proba >= 0.60, 미보유 종목을 proba 내림차순으로 빈 슬롯에 배정
- 진입 D+1 종가, 청산은 라벨의 touch_time (ret_tb 그대로), 거래비용 왕복 0.2%
- 슬롯은 청산일(touch_time) <= D 이면 D 신호로 재사용 가능, 종목은 한 슬롯에만
- 각 슬롯은 독립 하위 계좌 (자기 거래만 복리), 포트폴리오 = 슬롯 평균, 빈 슬롯은 현금

G3~G5의 "제외"는 해당 거래의 수익을 0으로 두는 방식 (슬롯 배정은 그대로, 그 기간 슬롯 유휴)
-- 거래를 빼고 다시 배정하면 다른 종목이 들어와서 경로가 바뀌므로 보수적인 쪽을 택함.

사용법 (레포 루트에서, build_pool_kospi200_trend.py 실행 후):
    python src/backtest_trend_regime_kospi200.py

학습 횟수가 많음 (fold 약 38개 x arm 2 x seed 5) -- PC 사양에 따라 20~40분.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from dataguide_loader import load_indices
from feature_engineering_triple_barrier import FEATURE_COLS_BASE
from feature_engineering_trend import TREND_FEATURE_COLS, REGIME_COL
from build_pool_kospi200_trend import POOL_PATH, NUM_DAYS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

THRESHOLD = 0.60
N_SLOTS = 10
SEEDS = [42, 1, 7, 123, 2024]
TRAIN_DAYS, TEST_DAYS, STEP_DAYS, EMBARGO_DAYS = 300, 60, 60, NUM_DAYS
ROUND_TRIP_COST = 0.002
BH_COLLAPSE = -0.30

ARMS = {
    "BASE": FEATURE_COLS_BASE,
    "BASE+TREND": FEATURE_COLS_BASE + TREND_FEATURE_COLS,
}
XGB_PARAMS = dict(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0, eval_metric="logloss",
)


# ------------------------------------------------------------------
# 1. 데이터 / 분할 / 학습
# ------------------------------------------------------------------
def load_pool() -> pd.DataFrame:
    df = pd.read_csv(POOL_PATH, parse_dates=["date", "touch_time"], dtype={"ticker": str, "sector": str})
    df["label_tb_binary"] = (df["label_tb"] > 0).astype(int)
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def walk_forward_splits_by_date(dates: pd.Series):
    unique = np.sort(dates.unique())
    splits, start = [], 0
    while start + TRAIN_DAYS + EMBARGO_DAYS + TEST_DAYS <= len(unique):
        train = unique[start:start + TRAIN_DAYS]
        t0 = start + TRAIN_DAYS + EMBARGO_DAYS
        splits.append((train, unique[t0:t0 + TEST_DAYS]))
        start += STEP_DAYS
    return splits


def predict_oos(df: pd.DataFrame, cols: list, seed: int, splits) -> np.ndarray:
    """pool 행과 같은 길이의 OOS 확률 배열 (test에 안 들어간 행은 NaN)."""
    X = df[cols].to_numpy(np.float32)
    y = df["label_tb_binary"].to_numpy()
    dates = df["date"].to_numpy()
    proba = np.full(len(df), np.nan)
    for train_dates, test_dates in splits:
        tr = np.isin(dates, train_dates)
        te = np.isin(dates, test_dates)
        if len(np.unique(y[tr])) < 2:
            continue
        model = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed)
        model.fit(X[tr], y[tr])
        proba[te] = model.predict_proba(X[te])[:, 1]
    return proba


# ------------------------------------------------------------------
# 2. 슬롯 포트폴리오
# ------------------------------------------------------------------
def simulate_portfolio(df: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    cand = df.assign(proba=proba)
    cand = cand[cand["proba"] >= THRESHOLD].sort_values(["date", "proba"], ascending=[True, False])

    slot_busy_until = [pd.Timestamp.min] * N_SLOTS
    held_until: dict[str, pd.Timestamp] = {}
    trades = []
    for row in cand.itertuples(index=False):
        d = row.date
        if held_until.get(row.ticker, pd.Timestamp.min) > d:
            continue
        free = [k for k in range(N_SLOTS) if slot_busy_until[k] <= d]
        if not free:
            continue
        k = free[0]
        slot_busy_until[k] = row.touch_time
        held_until[row.ticker] = row.touch_time
        trades.append({
            "date": d, "ticker": row.ticker, "sector": row.sector, "slot": k,
            "touch_time": row.touch_time, "holding_rows": row.holding_rows_tb,
            "net_return": row.ret_tb - ROUND_TRIP_COST, "proba": row.proba,
            "forced_exit": row.forced_exit,
            "regime": "up" if getattr(row, REGIME_COL) > 0 else "down",
        })
    return pd.DataFrame(trades)


def portfolio_return(trades: pd.DataFrame, keep: pd.Series | None = None) -> float:
    if trades.empty:
        return 0.0
    r = trades["net_return"] if keep is None else trades["net_return"].where(keep, 0.0)
    per_slot = (1 + r).groupby(trades["slot"]).prod()
    per_slot = per_slot.reindex(range(N_SLOTS), fill_value=1.0)
    return per_slot.mean() - 1


def contribution(trades: pd.DataFrame, by) -> pd.Series:
    """로그수익 기여도 (슬롯 평균 기준이라 / N_SLOTS)."""
    return np.log1p(trades["net_return"]).groupby(by).sum() / N_SLOTS


# ------------------------------------------------------------------
# 3. 벤치마크
# ------------------------------------------------------------------
def bh(series: pd.Series) -> float:
    return series.iloc[-1] / series.iloc[0] - 1 if len(series) > 1 else 0.0


def bh_excluding_year(series: pd.Series, year: int) -> float:
    ret = 1.0
    for part in (series[series.index.year < year], series[series.index.year > year]):
        if len(part) > 1:
            ret *= part.iloc[-1] / part.iloc[0]
    return ret - 1


# ------------------------------------------------------------------
# 4. 관문
# ------------------------------------------------------------------
def evaluate_gates(trades_by: dict, arm: str, k200: pd.Series) -> tuple[pd.DataFrame, int]:
    bench = bh(k200)
    votes = {}
    for s in SEEDS:
        t = trades_by[(arm, s)]
        yearly = contribution(t, t["date"].dt.year)
        top = int(yearly.abs().idxmax())
        votes[top] = votes.get(top, 0) + 1
    dom = max(votes, key=votes.get)
    bench_excl = bh_excluding_year(k200, dom)

    rows = []
    for s in SEEDS:
        t = trades_by[(arm, s)]
        total = portfolio_return(t)
        total_base = portfolio_return(trades_by[("BASE", s)])
        excl_year = portfolio_return(t, t["date"].dt.year != dom)
        top5 = contribution(t, t["ticker"]).nlargest(5).index
        excl_top5 = portfolio_return(t, ~t["ticker"].isin(top5))
        top_sector = contribution(t, t["sector"]).idxmax()
        excl_sector = portfolio_return(t, t["sector"] != top_sector)
        rows.append({
            "arm": arm, "seed": s, "n_trades": len(t), "total_return": total, "bench_return": bench,
            "G1_beats_bench": bool(total > bench),
            "total_return_base": total_base, "G2_beats_base": bool(total > total_base),
            "excluded_year": dom, "return_excl_year": excl_year, "bench_excl_year": bench_excl,
            "G3_beats_bench_excl": bool(excl_year > bench_excl),
            "top5_tickers": ",".join(top5), "return_excl_top5": excl_top5,
            "G4_excl_top5_beats_bench": bool(excl_top5 > bench),
            "top_sector": top_sector, "return_excl_sector": excl_sector,
            "G5_excl_sector_beats_bench": bool(excl_sector > bench),
        })
    return pd.DataFrame(rows), dom


GATE_COLS = [("G1", "G1_beats_bench"), ("G2", "G2_beats_base"), ("G3", "G3_beats_bench_excl"),
             ("G4", "G4_excl_top5_beats_bench"), ("G5", "G5_excl_sector_beats_bench")]


def verdict(g: pd.DataFrame) -> str:
    n = {name: int(g[col].sum()) for name, col in GATE_COLS}
    summary = ", ".join(f"{k} {v}/{len(SEEDS)}" for k, v in n.items())
    if all(v == len(SEEDS) for v in n.values()):
        return f"[통과 후보] {summary} -- 다음: threshold·슬롯 수 축 PBO. PBO 전 채택 금지"
    if n["G2"] < len(SEEDS):
        return f"[실패] {summary} -- 추세 피처가 BASE를 5/5로 개선하지 못함"
    return f"[부분] {summary} -- BASE 대비 개선은 5/5지만 채택 관문 미달"


# ------------------------------------------------------------------
# 실행
# ------------------------------------------------------------------
if __name__ == "__main__":
    df = load_pool()
    splits = walk_forward_splits_by_date(df["date"])
    test_start, test_end = splits[0][1][0], splits[-1][1][-1]
    print(f"풀 {len(df):,}행, 종목 {df['ticker'].nunique()}개, fold {len(splits)}개, "
          f"평가 구간 {pd.Timestamp(test_start).date()} ~ {pd.Timestamp(test_end).date()}")

    k200 = load_indices()["kospi200"]
    k200 = k200[(k200.index >= test_start) & (k200.index <= test_end)]
    print(f"KOSPI200 Buy & Hold (평가 구간): {bh(k200):+.2%}")

    trades_by, signal_rows = {}, []
    for arm, cols in ARMS.items():
        for s in SEEDS:
            print(f"학습 중: {arm}, seed={s}")
            proba = predict_oos(df, cols, s, splits)
            in_test = ~np.isnan(proba)
            n_sig = pd.Series(proba >= THRESHOLD)[in_test].groupby(df.loc[in_test, "date"].values).sum()
            trades_by[(arm, s)] = simulate_portfolio(df, proba)
            signal_rows.append({"arm": arm, "seed": s, "mean_signals_per_day": n_sig.mean(),
                                "days_with_no_signal": float((n_sig == 0).mean())})

    print(f"\n[참고] 하루 평균 신호 수 (proba >= {THRESHOLD})")
    print(pd.DataFrame(signal_rows).round(3).to_string(index=False))

    print(f"\n{'=' * 70}\n[판정] threshold={THRESHOLD}, 슬롯 {N_SLOTS}개, 관문 G1~G5\n{'=' * 70}")
    all_gates = []
    for arm in ARMS:
        g, dom = evaluate_gates(trades_by, arm, k200)
        all_gates.append(g)
        bex = g["bench_excl_year"].iloc[0]
        print(f"\n--- {arm} (최대 기여 연도 {dom}, 제외 시 KOSPI200 {bex:+.2%}"
              f"{', 벤치마크 붕괴 -- 절대수익률 부호를 볼 것' if bex < BH_COLLAPSE else ''}) ---")
        show = ["seed", "n_trades", "total_return", "G1_beats_bench", "G2_beats_base",
                "return_excl_year", "G3_beats_bench_excl", "return_excl_top5", "G4_excl_top5_beats_bench",
                "top_sector", "return_excl_sector", "G5_excl_sector_beats_bench"]
        print(g[show].round(4).to_string(index=False))
        if arm == "BASE":
            print("(BASE의 G2는 자기 자신과 비교라 항상 False -- 무시)")
    print(f"\n>>> 판정 (BASE+TREND): {verdict(all_gates[1])}")

    # ---- H1: 진입 국면별 거래 성과 ----
    pooled = pd.concat([t.assign(arm=a, seed=s) for (a, s), t in trades_by.items()], ignore_index=True)
    by_regime = pooled.groupby(["arm", "regime"]).agg(
        n_trades=("net_return", "size"),
        win_rate=("net_return", lambda r: (r > 0).mean()),
        mean_net_return=("net_return", "mean"),
    )
    print(f"\n{'=' * 70}\n[H1] 진입 국면별 거래 성과 (5 seed 합산, {REGIME_COL} > 0 = up)\n{'=' * 70}")
    print(by_regime.round(4).to_string())
    down = by_regime.xs("down", level="regime")["mean_net_return"]
    h1 = down.get("BASE+TREND", np.nan) > down.get("BASE", np.nan)
    print(f">>> H1 (하락 추세 진입 건당 수익 TREND > BASE): {'채택' if h1 else '기각'} "
          f"({down.get('BASE+TREND', np.nan):+.2%} vs {down.get('BASE', np.nan):+.2%})")
    print(f"[참고] 상장폐지 강제청산 거래: {int(pooled['forced_exit'].sum())}건")

    pooled.to_csv(DATA_DIR / "trend_kospi200_trades.csv", index=False)
    pd.concat(all_gates).to_csv(DATA_DIR / "trend_kospi200_gates.csv", index=False)
    pd.DataFrame(signal_rows).to_csv(DATA_DIR / "trend_kospi200_signals.csv", index=False)
    print("\n저장 완료: data/trend_kospi200_*.csv -- 다음: analyze_trend_interactions_kospi200.py")