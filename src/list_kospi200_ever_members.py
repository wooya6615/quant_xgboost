"""
[DataGuide export 준비용] 2015-01 ~ 2026-07에 한 번이라도 KOSPI200에 편입된 종목 코드 목록.

DataGuide에서 "종목 선택" 칸에 붙여넣을 코드 목록(A + 6자리)을 만들고, 월초 기준 구성종목
스냅샷도 같이 저장함. 스냅샷은 DataGuide 편입여부 데이터의 교차검증용(build 단계에서
불일치율을 출력) -- 판정용 유니버스는 DataGuide 데이터를 씀 (사전등록 기준).

[pykrx 주의] get_index_portfolio_deposit_file(지수코드, 날짜) 순서. 날짜는 실제 영업일
문자열로 넘겨야 함 (None이면 누적 이력이 섞여서 200개가 아니라 343개가 나옴).
2014-05 이전 날짜는 데이터가 없음.

사용법 (레포 루트에서):
    python src/list_kospi200_ever_members.py

산출물:
    data/kospi200_ever_members_dataguide.txt   DataGuide 붙여넣기용 (한 줄에 하나, A005930 형식)
    data/kospi200_monthly_snapshot_pykrx.csv   월초 기준 (date, ticker) 구성종목 스냅샷
"""

import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # pykrx import보다 먼저
from pykrx import stock

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KOSPI200_INDEX_CODE = "1028"
START, END = "2015-01-01", "2026-07-17"
EXCLUDE = {"064350"}   # 선행 실험에서 이미 결과를 본 종목 -- 독립 검증을 위해 제외


def constituents_near(month_start: pd.Timestamp, max_days: int = 10) -> tuple[str, list[str]]:
    """
    월초부터 하루씩 넘기며 구성종목 조회가 성공하는 첫 영업일을 찾음.

    [수정 2026-12] stock.get_nearest_business_day_in_a_week()는 내부에서
    get_index_ohlcv_by_date()를 부르는데, 그 KRX 응답 컬럼이 바뀌어 빈 DataFrame이 오면서
    IndexError로 죽음. 그래서 영업일 계산을 pykrx에 맡기지 않음 -- 주말은 건너뛰고,
    공휴일은 빈 리스트(또는 예외)가 오면 다음 날로 넘어감.
    """
    for offset in range(max_days):
        d = month_start + pd.Timedelta(days=offset)
        if d.weekday() >= 5:
            continue
        ds = d.strftime("%Y%m%d")
        try:
            tickers = stock.get_index_portfolio_deposit_file(KOSPI200_INDEX_CODE, ds)
        except Exception as e:   # pykrx 내부 파싱 에러 등 -- 다음 날로
            print(f"  {ds} 조회 실패({type(e).__name__}), 다음 날 시도")
            tickers = []
        if len(tickers) > 0:
            return ds, list(tickers)
        time.sleep(0.3)
    raise RuntimeError(f"{month_start.date()}부터 {max_days}일 안에 구성종목을 못 받음 -- pykrx/KRX 상태 확인")


if __name__ == "__main__":
    rows = []
    for m in pd.date_range(START, END, freq="MS"):
        d, tickers = constituents_near(m)
        if not (150 <= len(tickers) <= 210):
            print(f"경고: {d} 구성종목 {len(tickers)}개 -- 200개 근처가 아님, 확인 필요")
        rows += [{"date": pd.Timestamp(d), "ticker": t} for t in tickers]
        print(f"{d}: {len(tickers)}개")
        time.sleep(0.3)   # KRX rate limit 방어

    snap = pd.DataFrame(rows)
    snap.to_csv(DATA_DIR / "kospi200_monthly_snapshot_pykrx.csv", index=False)

    ever = sorted(set(snap["ticker"]) - EXCLUDE)
    (DATA_DIR / "kospi200_ever_members_dataguide.txt").write_text(
        "\n".join(f"A{t}" for t in ever), encoding="utf-8"
    )
    print(f"\n한 번이라도 편입된 종목: {len(ever)}개 (064350 제외)")
    print("data/kospi200_ever_members_dataguide.txt 를 DataGuide 종목 선택에 붙여넣으세요.")