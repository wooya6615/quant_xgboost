"""
KOSPI200 시점별 구성종목 풀 데이터셋 생성 (docs/prereg_trend_regime_kospi200.md).

종목마다: BASE 13개 + TREND 4개 피처 -> triple-barrier 라벨(상장폐지 강제청산 반영)
-> 그날 KOSPI200 구성종목인 행만 남김 -> 전부 이어붙여 저장.

[상장폐지 처리] 기존 build_shifted_barrier_labels는 진입 후 num_days 거래일 가격이 없으면
그 이벤트를 버림. 상장폐지 종목은 폐지 직전 진입이 통째로 사라져서(보통 큰 손실 구간)
생존편향이 다시 생김. 그래서 상장폐지 종목만 수직 배리어를 마지막 거래일로 당겨서 그날 종가로
강제 청산. 라벨링 로직 자체(get_daily_volatility / get_vertical_barrier / apply_triple_barrier
/ get_bins)는 labeling_triple_barrier.py 것을 그대로 씀 -- 강제청산 분기만 추가.

사용법 (레포 루트에서, data/dataguide/ 에 export 파일을 넣은 뒤):
    python src/build_pool_kospi200_trend.py

산출물 (data/, gitignore 대상):
    pool_kospi200_trend.csv.gz       학습·매매용 (구성종목인 행만)
    pool_kospi200_trend_full.csv.gz  추세 피처 전체 기간 (null 비교에서 날짜 이동용)

종목 수가 많아서 시간이 꽤 걸림 (apply_triple_barrier가 이벤트마다 루프) -- N_JOBS로 병렬화.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dataguide_loader import load_prices, load_membership, load_indices, load_sectors, membership_daily
from feature_engineering import (
    add_momentum_features, add_volatility_features, add_volume_features, add_relative_strength_features,
)
from feature_engineering_triple_barrier import FEATURE_COLS_BASE
from feature_engineering_trend import TREND_FEATURE_COLS, compute_trend_features
from labeling_triple_barrier import (
    get_daily_volatility, get_vertical_barrier, apply_triple_barrier, get_bins,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POOL_PATH = DATA_DIR / "pool_kospi200_trend.csv.gz"
TREND_FULL_PATH = DATA_DIR / "pool_kospi200_trend_full.csv.gz"

PT_SL = (2, 1)
NUM_DAYS = 30
VOL_SPAN = 20
EXCLUDE = {"064350"}          # 선행 실험 종목 -- 독립 검증을 위해 제외
DELIST_GAP_DAYS = 5           # 마지막 가격일이 데이터 종료일보다 이만큼(거래일) 이르면 상장폐지로 봄
MIN_ROWS = 160                # 이보다 짧은 종목은 피처 워밍업도 안 돼서 제외
N_JOBS = -1


def build_labels(close: pd.Series, high: pd.Series, low: pd.Series, delisted: bool) -> pd.DataFrame:
    """
    build_shifted_barrier_labels와 같은 규칙(D일 신호 -> D+1 종가 진입, D 시점 변동성으로 배리어 폭,
    High/Low 장중 터치) + 상장폐지 종목 강제청산. 반환 인덱스는 결정일 D.
    """
    scaled_vol = get_daily_volatility(close, span=VOL_SPAN) * np.sqrt(NUM_DAYS)
    decision_dates = close.index[VOL_SPAN:-1]
    entry_dates = close.index[VOL_SPAN + 1:]
    target = pd.Series(scaled_vol.reindex(decision_dates).values, index=entry_dates).dropna()

    t1 = get_vertical_barrier(close, target.index, num_days=NUM_DAYS)
    forced = pd.DatetimeIndex([])
    if delisted:
        forced = target.index.difference(t1.index)
        forced = forced[forced < close.index[-1]]   # 진입 후 최소 하루는 가격이 있어야 함
        t1 = pd.concat([t1, pd.Series(close.index[-1], index=forced)]).sort_index()
    target = target.loc[t1.index]

    events = apply_triple_barrier(close, target.index, pt_sl=PT_SL, target=target, t1=t1, high=high, low=low)
    bins = get_bins(events, close)
    bins["forced_exit"] = bins.index.isin(forced)

    to_decision = dict(zip(entry_dates, decision_dates))
    bins.index = pd.DatetimeIndex([to_decision[d] for d in bins.index])
    bins["holding_rows_tb"] = close.index.get_indexer(bins["touch_time"]) - close.index.get_indexer(bins.index)
    return bins


def build_one(ticker: str, px: pd.DataFrame, bench: pd.DataFrame, member: pd.Series,
              sector: str, last_global_date: pd.Timestamp, all_dates: pd.DatetimeIndex):
    df = px.set_index("date")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    if len(df) < MIN_ROWS:
        return None, None

    gap = len(all_dates[(all_dates > df.index[-1]) & (all_dates <= last_global_date)])
    delisted = gap >= DELIST_GAP_DAYS

    df = add_momentum_features(df)
    df = add_volatility_features(df)
    df = add_volume_features(df)
    df = add_relative_strength_features(df, bench)
    trend = compute_trend_features(df, bench)
    df = df.join(trend)

    bins = build_labels(df["Close"], df["High"], df["Low"], delisted)
    df["label_tb"] = bins["label"]
    df["ret_tb"] = bins["ret"]
    df["touch_time"] = bins["touch_time"]
    df["holding_rows_tb"] = bins["holding_rows_tb"]
    df["forced_exit"] = bins["forced_exit"].astype(bool).reindex(df.index, fill_value=False)
    df["member"] = member.astype(bool).reindex(df.index, fill_value=False)
    df["ticker"] = ticker
    df["sector"] = sector
    df["delisted"] = delisted

    trend_full = df[TREND_FEATURE_COLS].dropna().assign(ticker=ticker)

    keep = ["ticker", "sector", "Close", *FEATURE_COLS_BASE, *TREND_FEATURE_COLS,
            "label_tb", "ret_tb", "touch_time", "holding_rows_tb", "forced_exit", "delisted"]
    pool = df[df["member"]][keep].replace([np.inf, -np.inf], np.nan)
    pool = pool.dropna(subset=FEATURE_COLS_BASE + TREND_FEATURE_COLS + ["label_tb", "ret_tb"])
    return pool, trend_full


if __name__ == "__main__":
    prices = load_prices()
    membership = load_membership()
    indices = load_indices()
    sectors = load_sectors()

    prices = prices[~prices["ticker"].isin(EXCLUDE)]
    bench = indices[["kospi"]].rename(columns={"kospi": "Close"})
    all_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    last_global = all_dates[-1]

    tickers = sorted(prices["ticker"].unique())
    print(f"\n종목 {len(tickers)}개 처리 시작 (병렬 N_JOBS={N_JOBS})")

    def job(t):
        px = prices[prices["ticker"] == t]
        m = membership_daily(membership, t, pd.DatetimeIndex(px["date"]))
        return build_one(t, px, bench, m, sectors.get(t, "UNKNOWN"), last_global, all_dates)

    results = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(job)(t) for t in tickers)

    pools = [p for p, _ in results if p is not None and not p.empty]
    trends = [tf for _, tf in results if tf is not None]
    pool = pd.concat(pools).sort_index()
    pool.index.name = "date"
    trend_full = pd.concat(trends).sort_index()
    trend_full.index.name = "date"

    # ---- 정합성 체크 (결과 보기 전에) ----
    per_date = pool.groupby(level=0)["ticker"].nunique()
    n_delisted = pool.loc[pool["delisted"], "ticker"].nunique()
    print(f"\n풀: {len(pool):,}행, 종목 {pool['ticker'].nunique()}개 (상장폐지 {n_delisted}개), "
          f"{pool.index.min().date()} ~ {pool.index.max().date()}")
    print(f"날짜당 종목 수: 중앙값 {per_date.median():.0f}, 최소 {per_date.min()}, 최대 {per_date.max()} "
          f"(라벨/워밍업 때문에 200보다 약간 적은 게 정상)")
    print(f"강제청산 이벤트: {int(pool['forced_exit'].sum())}건 / 평균 ret_tb {pool.loc[pool['forced_exit'], 'ret_tb'].mean():+.2%}")
    unknown = sorted(pool.loc[pool["sector"] == "UNKNOWN", "ticker"].unique())
    print(f"섹터 UNKNOWN 종목: {len(unknown)}개" + (f" -- {unknown[:10]}... 섹터 파일을 월간 시계열로 "
          f"다시 뽑을 것 (G5에서 UNKNOWN이 가짜 섹터로 묶임)" if unknown else ""))
    print(f"라벨 분포: {(pool['label_tb'] > 0).mean():.3f} (label_tb > 0 비율)")
    assert not pool[FEATURE_COLS_BASE + TREND_FEATURE_COLS].isna().any().any()
    assert not pool.reset_index().duplicated(["date", "ticker"]).any(), "(date, ticker) 중복"

    snap_path = DATA_DIR / "kospi200_monthly_snapshot_pykrx.csv"
    if snap_path.exists():   # 교차검증: pykrx 월초 스냅샷과 DataGuide 편입여부 비교
        snap = pd.read_csv(snap_path, parse_dates=["date"], dtype={"ticker": str})
        snap = snap[~snap["ticker"].isin(EXCLUDE)]
        rates = []
        for d, g in snap.groupby("date"):
            dg_d = membership.loc[(membership["date"] <= d)]
            if dg_d.empty:
                continue
            last = dg_d[dg_d["date"] == dg_d["date"].max()]
            dg_set = set(last.loc[last["member"], "ticker"])
            rates.append(len(set(g["ticker"]) ^ dg_set) / max(len(g), 1))
        print(f"pykrx 스냅샷 vs DataGuide 편입여부 불일치율: 평균 {np.mean(rates):.1%} "
              f"(리밸런싱 시점 차이로 몇 % 정도는 정상, 10% 넘으면 export 확인)")

    pool.to_csv(POOL_PATH)
    trend_full.to_csv(TREND_FULL_PATH)
    print(f"\n저장 완료: {POOL_PATH.name}, {TREND_FULL_PATH.name}")