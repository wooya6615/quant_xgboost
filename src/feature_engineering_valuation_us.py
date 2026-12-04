"""
미국 종목(KO 등)용 밸류에이션 feature -- feature_engineering_valuation.py(pykrx/KRX 기반)의
미국판 대체. KRX 전용 데이터라 KO에는 쓸 수 없어서 별도 모듈로 분리.

[설계 원칙]
1. PER/배당수익률은 반드시 '원본(비조정) 종가'로 계산함.
   build_triple_barrier_dataset()의 Close는 auto_adjust=True라 배당이 소급 반영된
   조정종가 -- 이걸로 PER을 계산하면 과거 PER이 실제보다 낮게 찍힘(KO는 배당이 꾸준해서 왜곡이 큼).
2. EPS는 '기간 종료일'이 아니라 SEC '공시일(filed)' 기준으로 붙임 (point-in-time).
   기간말(예: 3/31)로 붙이면 4~5월 공시 전 정보를 미리 쓰는 룩어헤드가 됨.
   공시 당일이 아니라 '다음 거래일부터' 사용(shift(1)) -- 공시 시각을 모르므로 보수적으로.
3. 재작성(restated) 값이 아니라 해당 기간의 '최초 공시본'만 사용.
4. PER<=0은 NaN 처리(기존 PER=0 버그 교훈). 호출부에서 per 계열은 dropna 대상에서 제외할 것.
   KO는 적자가 없어 is_loss는 상수가 되므로 feature에서 뺌.
5. PBR은 뺌 -- 발행주식수 point-in-time 처리가 번거롭고 KO는 무형자산 비중이 커서 의미가 약함.

Feature: per, per_zscore_252d, div  (KRX판 5~6개 -> 3개)

사용법 (레포 루트에서):
    python src/feature_engineering_valuation_us.py     # EPS 추출 결과 육안 확인용

전제: SEC는 User-Agent 헤더 필수 -- 아래 SEC_USER_AGENT를 본인 정보로 바꿀 것.
"""

import numpy as np
import pandas as pd
import requests
import yfinance as yf

FEATURE_COLS_VALUATION_US = ["per", "per_zscore_252d", "div"]

SEC_USER_AGENT = "wooya wooya@example.com"  # [수정 필요] SEC 요구사항: 이름 + 연락처
KO_CIK = "0000021344"


def _fetch_companyfacts(cik: str) -> dict:
    resp = requests.get(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
        headers={"User-Agent": SEC_USER_AGENT},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def load_ttm_eps(cik: str = KO_CIK, facts: dict | None = None) -> pd.Series:
    """
    공시일(filed)을 인덱스로 하는 TTM 희석 EPS 시리즈.
    분기 3개월 값 + (연간 - Q1~Q3 합)으로 Q4를 만들어 4분기 롤링 합산.
    facts를 넘기면 네트워크 호출 없이 그 JSON을 사용(테스트용).
    """
    if facts is None:
        facts = _fetch_companyfacts(cik)

    rows = facts["facts"]["us-gaap"]["EarningsPerShareDiluted"]["units"]["USD/shares"]
    d = pd.DataFrame(rows)
    for c in ["start", "end", "filed"]:
        d[c] = pd.to_datetime(d[c])
    d["days"] = (d["end"] - d["start"]).dt.days

    # 같은 기간이 이후 공시(비교연도 컬럼 등)에 재등장 -> 최초 공시본만 유지
    d = d.sort_values("filed").drop_duplicates(["start", "end"], keep="first")

    q = d[d["days"].between(80, 100)][["end", "filed", "val"]]               # 3개월 분기
    fy = d[d["days"].between(350, 380)][["start", "end", "filed", "val"]].copy()  # 연간

    def q4_value(row):
        inside = q[(q["end"] > row["start"]) & (q["end"] < row["end"])]
        return row["val"] - inside["val"].sum() if len(inside) == 3 else np.nan

    fy["val"] = fy.apply(q4_value, axis=1)

    quarters = pd.concat([q, fy[["end", "filed", "val"]]]).dropna().sort_values("end")
    quarters["ttm_eps"] = quarters["val"].rolling(4).sum()
    return quarters.dropna(subset=["ttm_eps"]).groupby("filed")["ttm_eps"].last()


def _to_daily_asof(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """이벤트(공시일) 인덱스 시리즈를 거래일 인덱스로 forward-fill."""
    return series.reindex(index.union(series.index)).sort_index().ffill().reindex(index)


def add_valuation_features_us(
    df: pd.DataFrame,
    ticker: str = "KO",
    cik: str = KO_CIK,
    eps: pd.Series | None = None,
    raw_close: pd.Series | None = None,
    dividends: pd.Series | None = None,
) -> pd.DataFrame:
    """
    df: BASE feature 데이터셋 (DatetimeIndex, 조정종가 Close 포함).
    eps/raw_close/dividends를 넘기면 네트워크 호출 없이 사용(테스트용).
    """
    start = str(df.index.min().date())
    end = str((df.index.max() + pd.Timedelta(days=1)).date())  # yfinance end는 배타적

    if raw_close is None:
        raw = yf.download(ticker, start=start, end=end, auto_adjust=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw_close = raw["Close"]
    raw_close = raw_close.reindex(df.index)

    if eps is None:
        eps = load_ttm_eps(cik)
    eps_daily = _to_daily_asof(eps, df.index).shift(1)  # 공시 다음 거래일부터 사용

    if dividends is None:
        dividends = yf.Ticker(ticker).dividends
    dividends = dividends.copy()
    if getattr(dividends.index, "tz", None) is not None:
        dividends.index = dividends.index.tz_localize(None)
    ttm_div = (
        dividends.reindex(df.index.union(dividends.index)).sort_index().fillna(0)
        .rolling("365D").sum().reindex(df.index)
    )

    out = df.copy()
    out["per"] = (raw_close / eps_daily).where(eps_daily > 0, np.nan)
    out["div"] = ttm_div / raw_close
    out["per_zscore_252d"] = (
        (out["per"] - out["per"].rolling(252, min_periods=60).mean())
        / out["per"].rolling(252, min_periods=60).std()
    )
    out[FEATURE_COLS_VALUATION_US] = out[FEATURE_COLS_VALUATION_US].replace([np.inf, -np.inf], np.nan)
    # ⚠️ 여기서 dropna 안 함 -- per 계열 NaN은 XGBoost 네이티브 결측치 처리에 맡김
    return out


if __name__ == "__main__":
    ttm = load_ttm_eps(KO_CIK)
    print("최근 TTM EPS (공시일 기준) -- KO 실제 EPS와 맞는지 육안 확인:")
    print(ttm.tail(10).round(3).to_string())