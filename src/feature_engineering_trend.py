"""
추세(국면) 피처 4개 -- docs/prereg_trend_regime_features.md 에서 정의 고정.

BASE 13개 피처의 최장 lookback은 약 20~26일(return_20d, MACD EMA26)이라
"장기적으로 상승 추세인지 하락 추세인지"를 모델이 직접 볼 수 없음. 그 빈자리를
60~120일 추세 피처로 채움.

[룩어헤드 방지] 전부 trailing rolling -- 그날 종가까지의 데이터만 사용.
중심 이동평균, zigzag/고저점 라벨링, HP 필터처럼 미래가 섞이는 방법은 쓰지 않음.

[워밍업] MA는 원본 가격 시계열(load_data 결과, 2015-01-01부터) 위에서 계산한 뒤
기존 triple-barrier 데이터셋에 날짜 기준으로 붙임. 이미 dropna된 데이터셋 위에서
계산하면 워밍업 구간이 이중으로 잘려서 행이 불필요하게 더 줄어듦.
"""

import numpy as np
import pandas as pd

TREND_FEATURE_COLS = [
    "ma_ratio_60",       # Close / MA60 - 1
    "ma_ratio_120",      # Close / MA120 - 1
    "ma60_slope_20",     # MA60 / MA60(20행 전) - 1
    "mkt_ma_ratio_120",  # KOSPI Close / KOSPI MA120 - 1
]

# 진단용 국면 구분 (판정에는 안 씀): ma_ratio_60 > 0 이면 상승 추세
REGIME_COL = "ma_ratio_60"


def compute_trend_features(price: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    """
    price: 종목 원본 OHLCV (load_data 결과, 'Close' 필수)
    bench: 지수 원본 OHLCV (load_data 결과, 'Close' 필수)
    반환: price.index 기준 TREND_FEATURE_COLS 4개 컬럼 DataFrame
    """
    close = price["Close"]
    ma60 = close.rolling(60).mean()
    ma120 = close.rolling(120).mean()

    out = pd.DataFrame(index=price.index)
    out["ma_ratio_60"] = close / ma60 - 1
    out["ma_ratio_120"] = close / ma120 - 1
    out["ma60_slope_20"] = ma60 / ma60.shift(20) - 1

    # 지수는 지수 자체 거래일 기준으로 먼저 계산한 뒤 종목 날짜에 맞춤.
    # 종목만 쉬는 날(거래정지 등)이 있어도 지수 MA가 왜곡되지 않게 하려는 것.
    # ffill은 "가장 최근 과거 값"만 가져오므로 미래 정보 유입 없음.
    b_close = bench["Close"]
    mkt = b_close / b_close.rolling(120).mean() - 1
    out["mkt_ma_ratio_120"] = mkt.reindex(price.index, method="ffill")

    return out.replace([np.inf, -np.inf], np.nan)


def attach_trend_features(dataset: pd.DataFrame, trend: pd.DataFrame) -> pd.DataFrame:
    """
    기존 triple-barrier 데이터셋에 추세 피처를 날짜로 붙이고, 추세 피처가 NaN인
    워밍업 구간을 제거. BASE/BASE+TREND 두 arm이 같은 행 집합을 쓰도록 하는 게 목적.
    """
    merged = dataset.join(trend[TREND_FEATURE_COLS], how="left")
    before = len(merged)
    merged = merged.dropna(subset=TREND_FEATURE_COLS)
    print(f"추세 피처 워밍업으로 {before - len(merged)}행 제거 "
          f"({before} -> {len(merged)}), 시작일 {merged.index[0].date()}")
    return merged