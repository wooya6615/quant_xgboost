"""
KO(코카콜라) triple-barrier pt_sl=(3,1), num_days=30 -- BASE vs COMBINED(+밸류에이션) 비교.

배경: quant_xgboost의 064350 파이프라인(backtest_num_days30_064350.py /
backtest_pt2_5sl1_nd30_064350.py)과 동일한 구조(threshold 스윕 + 5-seed 전체기간 ->
5/5 통과 threshold 중 최고 -> 자체 최대기여연도 자동탐지 국면검증 -> 거래 집중도)를
KO에 적용하고, BASE(13개)와 COMBINED(BASE + 미국용 밸류에이션 3개)를 같은 조건으로 비교.

[주의 1] pt_sl=(3,1)은 064350에서 이미 한 번 탈락한 파라미터(nd=20에서 threshold PBO 86.9%,
nd=30 pt_sl PBO에서 0/252). 다만 KO는 별개 종목이라 새 실험으로 취급하되, 사전등록
(docs/prereg_ko_pt3sl1_nd30.md)에 적은 값에서 결과를 보고 바꾸지 말 것.

[주의 2] BASE와 COMBINED는 '완전히 같은 행 집합'으로 비교함 -- 밸류에이션 때문에 행이
달라지면 비교가 오염됨(공정한 ablation). per 계열은 legitimate NaN이라 dropna 대상에서 제외하고
XGBoost 네이티브 결측치 처리에 맡김(기존 PER=0 버그 교훈).

[주의 3] 벤치마크는 ^GSPC (기본값 ^KS11이면 excess_return이 코스피 기준으로 계산됨).
캐시 CSV가 예전 설정으로 만들어졌을 수 있으면 FORCE_REBUILD=True로 재생성할 것.

사용법 (레포 루트에서):
    python src/backtest_pt3sl1_nd30_KO.py

전제:
    feature_engineering_triple_barrier.py, feature_engineering_valuation_us.py와
    같은 폴더(src/)에 있어야 함. SEC_USER_AGENT(feature_engineering_valuation_us.py) 설정 필요.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from feature_engineering_triple_barrier import build_triple_barrier_dataset, FEATURE_COLS_BASE
from feature_engineering_valuation_us import (
    add_valuation_features_us, FEATURE_COLS_VALUATION_US, KO_CIK,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TICKER_KRX = "NVDA"   # 파일명용 라벨 (KRX 코드 아님)
TICKER = "NVDA"
BENCHMARK = "^GSPC"
PT_SL = (2, 1)
NUM_DAYS = 10
THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
SEEDS = [42, 1, 7, 123, 2024]
TRAIN_SIZE, TEST_SIZE, STEP, EMBARGO = 300, 60, 60, NUM_DAYS
ROUND_TRIP_COST = 0.002  # 한국 거래세 포함 값 -- 기존 실험과 비교 가능성 위해 유지(미국은 실제로 더 낮음)
FORCE_REBUILD = False

FEATURE_SETS = {
    "BASE": FEATURE_COLS_BASE,
    "COMBINED": FEATURE_COLS_BASE + FEATURE_COLS_VALUATION_US,
}
# per 계열은 legitimate NaN(공시 전 구간/적자) -> 필수 dropna 대상에서 제외. div만 필수.
REQUIRED_COLS = FEATURE_COLS_BASE + ["div", "label_tb"]


def config_label() -> str:
    return f"pt{PT_SL[0]}sl{PT_SL[1]}_nd{NUM_DAYS}_hl"


def build_and_save_dataset() -> pd.DataFrame:
    """BASE 데이터셋 -> 밸류에이션 추가 -> BASE/COMBINED 공통 행 집합으로 정리."""
    base_path = DATA_DIR / f"{TICKER_KRX}_features_triple_barrier_{config_label()}_base.csv"
    val_path = DATA_DIR / f"{TICKER_KRX}_features_triple_barrier_{config_label()}_valuation.csv"

    if val_path.exists() and not FORCE_REBUILD:
        print(f"이미 존재함, 재사용: {val_path.name}")
        df = pd.read_csv(val_path, index_col=0, parse_dates=True).sort_index()
    else:
        if base_path.exists() and not FORCE_REBUILD:
            print(f"이미 존재함, 재사용: {base_path.name}")
            base = pd.read_csv(base_path, index_col=0, parse_dates=True).sort_index()
        else:
            print(f"pt_sl={PT_SL}, num_days={NUM_DAYS} 데이터 생성 중 (benchmark={BENCHMARK})...")
            base = build_triple_barrier_dataset(
                ticker=TICKER, benchmark=BENCHMARK, pt_sl=PT_SL, num_days=NUM_DAYS,
            )
            base.to_csv(base_path)
            print(f"저장 완료: {base_path.name} ({base.shape[0]}행)")

        print("밸류에이션 feature 추가 중 (SEC companyfacts + yfinance 원본 종가/배당)...")
        df = add_valuation_features_us(base, ticker=TICKER, cik=KO_CIK)
        df.to_csv(val_path)
        print(f"저장 완료: {val_path.name} ({df.shape[0]}행)")

    if "label_tb_binary" not in df.columns:
        df["label_tb_binary"] = (df["label_tb"] > 0).astype(int)

    # BASE/COMBINED 공통 행 집합 (per 계열 NaN은 그대로 둠)
    n_before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=REQUIRED_COLS)
    print(f"공통 행 집합: {n_before} -> {len(df)}행 "
          f"(per NaN 비율 {df['per'].isna().mean():.1%}, per_zscore NaN 비율 {df['per_zscore_252d'].isna().mean():.1%})")
    return df


def walk_forward_splits(n_rows, train_size, test_size, step, embargo):
    splits = []
    start = 0
    while start + train_size + embargo + test_size <= n_rows:
        train_idx = range(start, start + train_size)
        test_start = start + train_size + embargo
        test_idx = range(test_start, test_start + test_size)
        splits.append((train_idx, test_idx))
        start += step
    return splits


def generate_trades(df: pd.DataFrame, threshold: float, random_state: int,
                    feature_cols: list) -> pd.DataFrame:
    X = df[feature_cols]
    y = df["label_tb_binary"]
    splits = walk_forward_splits(len(df), TRAIN_SIZE, TEST_SIZE, STEP, EMBARGO)

    trades = []
    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[list(train_idx)], y.iloc[list(train_idx)]
        if y_train.nunique() < 2:
            continue

        model = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            eval_metric="logloss", random_state=random_state,
        )
        model.fit(X_train, y_train)

        test_positions = list(test_idx)
        proba = model.predict_proba(X.iloc[test_positions])[:, 1]

        i = 0
        while i < len(test_positions):
            if proba[i] >= threshold:
                row_idx = test_positions[i]
                entry_date = df.index[row_idx]
                gross_return = df["ret_tb"].iloc[row_idx]
                holding = max(int(df["holding_rows_tb"].iloc[row_idx]), 1)

                if pd.notna(gross_return):
                    trades.append({
                        "entry_date": entry_date,
                        "net_return": gross_return - ROUND_TRIP_COST,
                        "holding_rows": holding,
                    })
                i += holding
            else:
                i += 1

    return pd.DataFrame(trades, columns=["entry_date", "net_return", "holding_rows"])


def buy_and_hold_return(df: pd.DataFrame) -> float:
    return df["Close"].iloc[-1] / df["Close"].iloc[0] - 1


def find_dominant_year(df: pd.DataFrame, threshold: float, seeds: list, feature_cols: list):
    year_votes = {}
    for seed in seeds:
        trades = generate_trades(df, threshold, seed, feature_cols)
        if trades.empty:
            continue
        trades["year"] = trades["entry_date"].dt.year
        yearly = trades.groupby("year")["net_return"].apply(lambda r: (1 + r).prod() - 1)
        top_year = yearly.abs().idxmax()
        year_votes[top_year] = year_votes.get(top_year, 0) + 1
    return max(year_votes, key=year_votes.get) if year_votes else None


def bh_return_excluding_year(df: pd.DataFrame, exclude_year: int) -> float:
    """제외 연도를 '건너뛰고' 이어붙인 Buy & Hold -- 그 해의 시작/종료 구간 수익률만 뺌."""
    before = df[df.index.year < exclude_year]
    after = df[df.index.year > exclude_year]
    ret = 1.0
    if len(before) > 1:
        ret *= before["Close"].iloc[-1] / before["Close"].iloc[0]
    if len(after) > 1:
        ret *= after["Close"].iloc[-1] / after["Close"].iloc[0]
    return ret - 1


def run_full_sweep(df: pd.DataFrame, name: str, feature_cols: list, bh_full: float) -> pd.DataFrame:
    print(f"\n{'=' * 60}\n=== [{name}] 전체기간 threshold 스윕 "
          f"(pt_sl={PT_SL}, num_days={NUM_DAYS}, feature {len(feature_cols)}개) ===\n{'=' * 60}")
    rows = []
    for threshold in THRESHOLDS:
        for seed in SEEDS:
            trades = generate_trades(df, threshold, seed, feature_cols)
            net_total = (1 + trades["net_return"]).prod() - 1 if not trades.empty else np.nan
            rows.append({
                "threshold": threshold, "seed": seed, "n_trades": len(trades),
                "net_total_return": net_total, "bh_return": bh_full,
                "beats_bh": (net_total > bh_full) if pd.notna(net_total) else False,
            })
    full_df = pd.DataFrame(rows)
    print(full_df.round(4).to_string(index=False))
    return full_df


def run_regime_and_concentration(df: pd.DataFrame, name: str, feature_cols: list,
                                 full_df: pd.DataFrame) -> None:
    summary = full_df.groupby("threshold").agg(
        win_seeds=("beats_bh", "sum"), mean_net_return=("net_total_return", "mean"),
        mean_n_trades=("n_trades", "mean"),
    ).reset_index()
    print(f"\n=== [{name}] threshold별 5-seed 요약 ===")
    print(summary.round(4).to_string(index=False))

    passing = summary[summary["win_seeds"] == len(SEEDS)]
    if passing.empty:
        print(f"\n[{name}] 5/5 통과 threshold 없음 -- 이 설정은 여기서 탈락")
        return

    best_threshold = passing.sort_values("mean_net_return", ascending=False).iloc[0]["threshold"]
    print(f"\n[{name}] 5/5 통과 threshold 중 최고: {best_threshold} -- 국면검증 진행")

    dominant_year = find_dominant_year(df, best_threshold, SEEDS, feature_cols)
    if dominant_year is None:
        print(f"[{name}] 거래가 없어 국면검증 불가")
        return
    print(f"최대 기여 연도: {dominant_year}")

    bh_excl = bh_return_excluding_year(df, dominant_year)
    excl_rows = []
    for seed in SEEDS:
        trades = generate_trades(df, best_threshold, seed, feature_cols)
        if trades.empty:
            net_total = np.nan
        else:
            trades["year"] = trades["entry_date"].dt.year
            remaining = trades[trades["year"] != dominant_year]
            net_total = (1 + remaining["net_return"]).prod() - 1 if not remaining.empty else np.nan
        excl_rows.append({
            "seed": seed, "net_total_return_excl": net_total,
            "bh_return_excl": bh_excl,
            "beats_bh": (net_total > bh_excl) if pd.notna(net_total) else False,
        })
    excl_df = pd.DataFrame(excl_rows)
    print(f"\n=== [{name}] {dominant_year}년 제외 재검증 (threshold={best_threshold}) ===")
    print(excl_df.round(4).to_string(index=False))
    print(f"\nBuy&Hold({dominant_year}년 제외): {bh_excl:+.2%} "
          f"{'(벤치마크 붕괴 -- 절대수익률 부호를 볼 것)' if bh_excl < -0.3 else ''}")

    print(f"\n=== [{name}] 거래 집중도 (threshold={best_threshold}, seed=42/1) ===")
    for seed in [42, 1]:
        trades = generate_trades(df, best_threshold, seed, feature_cols).sort_values("entry_date")
        if len(trades) < 6:
            print(f"  seed={seed}: 총 {len(trades)}건 -- 표본이 너무 적어 집중도 판단 불가")
            continue
        total = (1 + trades["net_return"]).prod() - 1
        by_size = trades.sort_values("net_return", ascending=False)
        top5_returns = by_size.head(5)["net_return"].tolist()
        remaining5 = trades.drop(by_size.head(5).index)
        remaining5_return = (1 + remaining5["net_return"]).prod() - 1
        print(f"  seed={seed}: 총 {len(trades)}건, 총수익 {total:+.2%}, "
              f"상위5개 제외시 {remaining5_return:+.2%} -- {[f'{r:+.1%}' for r in top5_returns]}")


def compare_base_vs_combined(full_by_set: dict) -> None:
    cmp = full_by_set["BASE"].merge(
        full_by_set["COMBINED"], on=["threshold", "seed"], suffixes=("_base", "_comb"),
    )
    cmp["comb_better"] = cmp["net_total_return_comb"] > cmp["net_total_return_base"]
    grp = cmp.groupby("threshold").agg(
        base_mean=("net_total_return_base", "mean"),
        comb_mean=("net_total_return_comb", "mean"),
        comb_better_seeds=("comb_better", "sum"),
        base_win_bh=("beats_bh_base", "sum"),
        comb_win_bh=("beats_bh_comb", "sum"),
    ).reset_index()
    print(f"\n{'=' * 60}\n=== BASE vs COMBINED (같은 행/시드/fold, threshold별) ===\n{'=' * 60}")
    print(grp.round(4).to_string(index=False))
    print("\n해석: comb_better_seeds가 threshold 대부분에서 5/5가 아니면 밸류에이션 개선을 주장할 수 없음.")
    print("      평균 수익률 차이만 보지 말고 시드별 부호 일관성을 볼 것 (기존 ablation 기준 5/5).")


if __name__ == "__main__":
    df = build_and_save_dataset()
    print(f"\n라벨 분포(label_tb_binary): {df['label_tb_binary'].value_counts(normalize=True).round(4).to_dict()}")
    print(f"행 수: {len(df)}, 기간: {df.index.min().date()} ~ {df.index.max().date()}")
    bh_full = buy_and_hold_return(df)
    print(f"Buy&Hold(전체기간, 조정종가 기준): {bh_full:+.2%}")

    full_by_set = {}
    for name, cols in FEATURE_SETS.items():
        full_by_set[name] = run_full_sweep(df, name, cols, bh_full)
        run_regime_and_concentration(df, name, cols, full_by_set[name])

    compare_base_vs_combined(full_by_set)

    print(f"\n{'=' * 60}")
    print("[비교 가이드]")
    print("- 먼저 BASE가 5/5 + 국면제외 + 집중도를 통과하는지부터 볼 것. BASE에 신호가 없으면")
    print("  COMBINED 비교는 노이즈끼리의 비교임.")
    print("- COMBINED가 BASE보다 나으려면: threshold 대부분에서 comb_better_seeds=5 이고,")
    print("  COMBINED 자체도 국면제외/집중도를 통과해야 함 (AUC/평균수익률만으로 판단 금지).")
    print("- 여기까지 통과해도 (3,1)은 064350에서 threshold PBO로 뒤집힌 전례가 있으므로")
    print("  threshold 축 PBO(compute_pbo_threshold_* 패턴)를 반드시 별도로 확인할 것.")
    print("- threshold를 7개로 넓혔으므로 '5/5 통과 중 최고'를 고르는 과정 자체의 탐색 위험도 존재.")