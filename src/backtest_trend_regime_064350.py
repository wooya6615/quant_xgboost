"""
[판정 스크립트] 064350 BASE vs BASE+TREND -- docs/prereg_trend_regime_features.md

추세 피처 4개(feature_engineering_trend.py)를 BASE 13개에 더했을 때 실제 매매 성과가
나아지는지를 사전등록한 관문 G1~G4로 판정. 판정 threshold는 0.60 하나로 고정이고,
나머지 threshold는 참고용 출력만 함.

설계 메모:
- 두 arm은 같은 행 집합(추세 피처 워밍업 제거 후)에서 비교. 그래서 이번 BASE 수치는
  production 기록과 fold 경계가 달라 정확히 같지 않음 -- 이번 실행의 BASE 대비로만 봄.
- fold마다 모델을 한 번만 학습해서 OOS 확률을 저장해 두고, threshold별 거래는 그
  확률로 시뮬레이션함. 거래 규칙(진입 후 holding_rows_tb만큼 건너뛰기, fold 경계에서
  리셋)은 backtest_num_days30_064350.py와 동일.

사용법 (레포 루트에서):
    python src/backtest_trend_regime_064350.py

산출물 (data/, gitignore 대상):
    064350_features_tb_pt2sl1_nd30_hl_trend.csv   추세 피처가 붙은 데이터셋 (진단 스크립트가 재사용)
    trend_regime_trades_064350.csv                threshold=0.60 거래 내역 (arm x seed)
    trend_regime_sweep_064350.csv                 threshold 스윕 (참고용)
    trend_regime_gates_064350.csv                 G1~G4 seed별 결과
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from feature_engineering import load_data
from feature_engineering_triple_barrier import build_triple_barrier_dataset, FEATURE_COLS_BASE
from feature_engineering_trend import (
    TREND_FEATURE_COLS, REGIME_COL, compute_trend_features, attach_trend_features,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TICKER_KRX = "064350"
TICKER = "064350.KS"
BENCHMARK = "^KS11"
START, END = "2015-01-01", "2026-07-18"   # build_triple_barrier_dataset 기본값과 동일해야 함
PT_SL = (2, 1)
NUM_DAYS = 30

VERDICT_THRESHOLD = 0.60                  # 사전등록 고정값
SWEEP_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]   # 참고용
SEEDS = [42, 1, 7, 123, 2024]
TRAIN_SIZE, TEST_SIZE, STEP, EMBARGO = 300, 60, 60, NUM_DAYS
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

TREND_DATASET_PATH = DATA_DIR / f"{TICKER_KRX}_features_tb_pt{PT_SL[0]}sl{PT_SL[1]}_nd{NUM_DAYS}_hl_trend.csv"


# ------------------------------------------------------------------
# 1. 데이터
# ------------------------------------------------------------------
def build_dataset() -> pd.DataFrame:
    base_path = DATA_DIR / f"{TICKER_KRX}_features_triple_barrier_pt{PT_SL[0]}sl{PT_SL[1]}_nd{NUM_DAYS}_hl_base.csv"
    if base_path.exists():
        print(f"기존 BASE 데이터셋 재사용: {base_path.name}")
        base = pd.read_csv(base_path, index_col=0, parse_dates=True).sort_index()
    else:
        print("BASE 데이터셋 생성 중...")
        base = build_triple_barrier_dataset(ticker=TICKER, pt_sl=PT_SL, num_days=NUM_DAYS)
        base.to_csv(base_path)

    if "label_tb_binary" not in base.columns:
        base["label_tb_binary"] = (base["label_tb"] > 0).astype(int)

    price, bench = load_data(TICKER, BENCHMARK, START, END)
    trend = compute_trend_features(price, bench)
    df = attach_trend_features(base, trend)

    # 데이터 정합성 체크 (workflow 원칙: 결과 보기 전에 먼저)
    nan_rate = df[FEATURE_COLS_BASE + TREND_FEATURE_COLS].isna().mean()
    assert nan_rate.max() == 0, f"피처에 NaN 남아있음:\n{nan_rate[nan_rate > 0]}"
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()
    print(f"최종 {len(df)}행, {df.index[0].date()} ~ {df.index[-1].date()}")

    df.to_csv(TREND_DATASET_PATH)
    return df


# ------------------------------------------------------------------
# 2. 모델 / 거래 시뮬레이션
# ------------------------------------------------------------------
def walk_forward_splits(n_rows, train_size, test_size, step, embargo):
    splits, start = [], 0
    while start + train_size + embargo + test_size <= n_rows:
        test_start = start + train_size + embargo
        splits.append((range(start, start + train_size), range(test_start, test_start + test_size)))
        start += step
    return splits


def predict_oos(df: pd.DataFrame, feature_cols: list, seed: int) -> list:
    """fold별 (test 행 위치 리스트, OOS 확률 배열) 목록."""
    X, y = df[feature_cols], df["label_tb_binary"]
    out = []
    for train_idx, test_idx in walk_forward_splits(len(df), TRAIN_SIZE, TEST_SIZE, STEP, EMBARGO):
        y_train = y.iloc[list(train_idx)]
        if y_train.nunique() < 2:
            continue
        model = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed)
        model.fit(X.iloc[list(train_idx)], y_train)
        positions = list(test_idx)
        out.append((positions, model.predict_proba(X.iloc[positions])[:, 1]))
    return out


def simulate_trades(df: pd.DataFrame, folds: list, threshold: float) -> pd.DataFrame:
    trades = []
    for positions, proba in folds:
        i = 0
        while i < len(positions):
            if proba[i] >= threshold:
                row = positions[i]
                gross = df["ret_tb"].iloc[row]
                holding = max(int(df["holding_rows_tb"].iloc[row]), 1)
                if pd.notna(gross):
                    trades.append({
                        "entry_date": df.index[row],
                        "net_return": gross - ROUND_TRIP_COST,
                        "holding_rows": holding,
                        "proba": proba[i],
                        "regime": "up" if df[REGIME_COL].iloc[row] > 0 else "down",
                    })
                i += holding
            else:
                i += 1
    return pd.DataFrame(trades, columns=["entry_date", "net_return", "holding_rows", "proba", "regime"])


def compound(r: pd.Series) -> float:
    return (1 + r).prod() - 1 if len(r) else np.nan


def buy_and_hold_return(df: pd.DataFrame) -> float:
    return df["Close"].iloc[-1] / df["Close"].iloc[0] - 1


def bh_return_excluding_year(df: pd.DataFrame, exclude_year: int) -> float:
    ret = 1.0
    for part in (df[df.index.year < exclude_year], df[df.index.year > exclude_year]):
        if len(part) > 1:
            ret *= part["Close"].iloc[-1] / part["Close"].iloc[0]
    return ret - 1


def dominant_year(trades_by_seed: dict) -> int:
    """seed별 |연도 복리수익률| 최대 연도의 최빈값 (backtest_num_days30_064350.py와 동일 규칙)."""
    votes = {}
    for trades in trades_by_seed.values():
        if trades.empty:
            continue
        yearly = trades.groupby(trades["entry_date"].dt.year)["net_return"].apply(compound)
        top = int(yearly.abs().idxmax())
        votes[top] = votes.get(top, 0) + 1
    return max(votes, key=votes.get) if votes else None


# ------------------------------------------------------------------
# 3. 관문 G1~G4
# ------------------------------------------------------------------
def evaluate_gates(df, trades, arm, bh_full) -> tuple[pd.DataFrame, int, float]:
    """trades: {(arm, seed): DataFrame} at VERDICT_THRESHOLD"""
    arm_trades = {s: trades[(arm, s)] for s in SEEDS}
    dom = dominant_year(arm_trades)
    bh_excl = bh_return_excluding_year(df, dom)

    rows = []
    for s in SEEDS:
        t = arm_trades[s]
        base_t = trades[("BASE", s)]
        net = compound(t["net_return"])
        net_base = compound(base_t["net_return"])
        net_excl = compound(t.loc[t["entry_date"].dt.year != dom, "net_return"])
        top5 = t.sort_values("net_return", ascending=False).head(5).index
        net_wo_top5 = compound(t.drop(top5)["net_return"])
        rows.append({
            "arm": arm, "seed": s, "n_trades": len(t),
            "net_return": net, "bh_return": bh_full,
            "G1_beats_bh": bool(net > bh_full),
            "net_return_base": net_base,
            "G2_beats_base": bool(net > net_base),
            "excluded_year": dom, "net_return_excl": net_excl, "bh_return_excl": bh_excl,
            "G3_beats_bh_excl": bool(net_excl > bh_excl),
            "net_return_wo_top5": net_wo_top5,
            "G4_wo_top5_positive": bool(net_wo_top5 > 0),
        })
    return pd.DataFrame(rows), dom, bh_excl


def verdict(gates: pd.DataFrame) -> str:
    passed = {g: int(gates[col].sum()) for g, col in [
        ("G1", "G1_beats_bh"), ("G2", "G2_beats_base"),
        ("G3", "G3_beats_bh_excl"), ("G4", "G4_wo_top5_positive"),
    ]}
    ok = {g: n == len(SEEDS) for g, n in passed.items()}
    summary = ", ".join(f"{g} {n}/{len(SEEDS)}" for g, n in passed.items())
    if all(ok.values()):
        return f"[통과 후보] {summary} -- 다음: BASE+TREND 기준 threshold PBO. PBO 전 production 교체 금지"
    if not ok["G2"]:
        return f"[실패] {summary} -- 추세 피처가 BASE를 5/5로 개선하지 못함"
    return f"[부분] {summary} -- BASE 대비 개선은 5/5지만 채택 관문 미달"


# ------------------------------------------------------------------
# 실행
# ------------------------------------------------------------------
if __name__ == "__main__":
    df = build_dataset()
    print(f"라벨 분포: {df['label_tb_binary'].value_counts(normalize=True).round(4).to_dict()}")
    bh_full = buy_and_hold_return(df)
    print(f"고정 구간 Buy & Hold: {bh_full:+.2%}")

    # fold별 OOS 확률은 (arm, seed)마다 한 번만 계산
    oos = {}
    for arm, cols in ARMS.items():
        for s in SEEDS:
            print(f"학습 중: {arm}, seed={s}")
            oos[(arm, s)] = predict_oos(df, cols, s)

    # ---- 참고용 threshold 스윕 ----
    sweep_rows = []
    for arm in ARMS:
        for th in SWEEP_THRESHOLDS:
            for s in SEEDS:
                t = simulate_trades(df, oos[(arm, s)], th)
                net = compound(t["net_return"])
                sweep_rows.append({"arm": arm, "threshold": th, "seed": s, "n_trades": len(t),
                                   "net_return": net, "beats_bh": bool(net > bh_full)})
    sweep = pd.DataFrame(sweep_rows)
    sweep_summary = sweep.groupby(["arm", "threshold"]).agg(
        seeds_beat_bh=("beats_bh", "sum"), mean_net_return=("net_return", "mean"),
        mean_n_trades=("n_trades", "mean"),
    ).unstack("arm")
    print(f"\n{'=' * 70}\n[참고용] threshold 스윕 -- 판정에 쓰지 않음\n{'=' * 70}")
    print(sweep_summary.round(3).to_string())

    # ---- 판정 (threshold 0.60 고정) ----
    trades = {(arm, s): simulate_trades(df, oos[(arm, s)], VERDICT_THRESHOLD)
              for arm in ARMS for s in SEEDS}

    print(f"\n{'=' * 70}\n[판정] threshold={VERDICT_THRESHOLD} 관문 G1~G4\n{'=' * 70}")
    all_gates = []
    for arm in ARMS:
        gates, dom, bh_excl = evaluate_gates(df, trades, arm, bh_full)
        all_gates.append(gates)
        show = ["seed", "n_trades", "net_return", "G1_beats_bh", "G2_beats_base",
                "net_return_excl", "G3_beats_bh_excl", "net_return_wo_top5", "G4_wo_top5_positive"]
        print(f"\n--- {arm} (최대 기여 연도 {dom} 제외 시 B&H {bh_excl:+.2%}"
              f"{', 벤치마크 붕괴 -- 절대수익률 부호를 볼 것' if bh_excl < BH_COLLAPSE else ''}) ---")
        print(gates[show].round(4).to_string(index=False))
        if arm == "BASE":
            print("(BASE의 G2는 자기 자신과 비교라 항상 False -- 무시)")

    trend_gates = all_gates[1]
    print(f"\n>>> 판정 (BASE+TREND): {verdict(trend_gates)}")

    # ---- 진단: 진입 시점 국면별 거래 성과 (판정에는 안 씀) ----
    pooled = pd.concat(
        [trades[(arm, s)].assign(arm=arm, seed=s) for arm in ARMS for s in SEEDS],
        ignore_index=True,
    )
    by_regime = pooled.groupby(["arm", "regime"]).agg(
        n_trades=("net_return", "size"),
        win_rate=("net_return", lambda r: (r > 0).mean()),
        mean_net_return=("net_return", "mean"),
    )
    print(f"\n{'=' * 70}\n[진단] 진입 시점 국면별 거래 성과 (5 seed 합산, {REGIME_COL} > 0 = up)\n{'=' * 70}")
    print(by_regime.round(4).to_string())

    # ---- 저장 ----
    pooled.to_csv(DATA_DIR / "trend_regime_trades_064350.csv", index=False)
    sweep.to_csv(DATA_DIR / "trend_regime_sweep_064350.csv", index=False)
    pd.concat(all_gates).to_csv(DATA_DIR / "trend_regime_gates_064350.csv", index=False)
    print(f"\n저장 완료: data/trend_regime_*.csv -- 다음: analyze_trend_interactions_064350.py")