"""
DataGuide(FnGuide) export 파일 -> 표준 long 포맷 변환.

[시계열 형식] 가격/편입여부/지수 (실제 export 기준, 머리글이 한국어):

    Refresh      | Last Updated: ...
    달력기준 / 코드 포트폴리오 / 아이템 포트폴리오 / 출력주기 / 비영업일 / 주말포함 / 기간 ...
    코드         | A000030       | A000030       | ...
    코드명       | (주)우리은행   | (주)우리은행   | ...
    유형         | SSC           | SSC           | ...
    아이템코드   | S410000650    | S410000660    | ...
    아이템명     | 수정시가(원)   | 수정고가(원)   | ...
    집계주기     | 일간          | 일간          | ...
    2015-01-02   | 10000         | 10000         | ...

[특정시점 형식] 업종 (load_sectors가 자동 판별):

    코드     | 코드명       | <아이템명>
    A000030  | (주)우리은행  | 금융

메타 행 위치나 개수는 설정에 따라 달라서, "코드"(또는 영문 "Symbol") / "아이템명"("Item Name")
행을 찾아 읽고 첫 날짜 행부터를 데이터로 봄. DATA_END 이후 날짜는 잘라냄 (사전등록 기간). 여러 파일(종목 수 제한 때문에 나눠서 뽑은 경우)은 data/dataguide/ 안에서 접두어로
찾아 합침. 항목 이름 -> 필드 매핑은 ITEM_RULES에서 부분 문자열로 함. **처음 실행 때 출력되는
"인식된 항목" 목록이 맞는지 꼭 확인할 것** -- 예상과 다르면 ITEM_RULES만 고치면 됨.

파일 배치 (data/dataguide/, gitignore 대상):
    prices_*.xlsx       수정시가/수정고가/수정저가/수정주가(종가)/거래량  (여러 파일 가능)
    membership_*.xlsx   KOSPI200 편입여부 시계열 (일별 또는 월별)
    index_*.xlsx        KOSPI, KOSPI200 지수 종가
    sector_*.xlsx       WICS 대분류(섹터명) -- 시계열이면 종목별 마지막 값을 씀
"""

import warnings
from pathlib import Path

import pandas as pd

DG_DIR = Path(__file__).resolve().parent.parent / "data" / "dataguide"
DATA_END = pd.Timestamp("2026-07-17")   # 사전등록 기간 끝 -- export가 더 길어도 여기서 자름

# 머리글 행 이름 (한국어 export / 영문 export 둘 다 허용)
LABEL_SYMBOL = ("코드", "Symbol")
LABEL_SYMBOL_NAME = ("코드명", "Symbol Name")
LABEL_ITEM_NAME = ("아이템명", "Item Name")

# (필드, 항목 이름에 들어있는 부분 문자열) -- 위에서부터 먼저 맞는 규칙 적용
ITEM_RULES = [
    ("open", ["시가"]),
    ("high", ["고가"]),
    ("low", ["저가"]),
    ("close", ["종가", "주가"]),
    ("volume", ["거래량"]),
    ("member", ["KOSPI200", "코스피200", "코스피 200", "편입"]),
    ("sector", ["WICS", "섹터", "업종", "산업분류"]),
]
INDEX_RULES = [   # 지수 파일은 Symbol Name으로 구분. KOSPI200을 먼저 검사해야 함
    ("kospi200", ["KOSPI200", "KOSPI 200", "코스피200", "코스피 200"]),
    ("kospi", ["KOSPI", "코스피"]),   # 코스피 종합 (I.001)
]
# FnGuide Sector Code (= WICS 대분류) -> 섹터명
FGSC_NAMES = {
    "FGSC.10": "에너지", "FGSC.15": "소재", "FGSC.20": "산업재", "FGSC.25": "경기관련소비재",
    "FGSC.30": "필수소비재", "FGSC.35": "건강관리", "FGSC.40": "금융", "FGSC.45": "IT",
    "FGSC.50": "커뮤니케이션서비스", "FGSC.55": "유틸리티",
}
MEMBER_TRUE = {"1", "1.0", "y", "yes", "o", "true", "편입", "포함"}


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, header=None, dtype=object)
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, header=None, dtype=object, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 읽을 수 없음: {path}")


def _parse_dates(col: pd.Series) -> pd.Series:
    """첫 열에 메타 텍스트와 날짜(문자열 또는 엑셀 날짜)가 섞여 있어서 원소별로 변환."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(col, errors="coerce")


def _find_row(raw: pd.DataFrame, labels: tuple) -> int:
    first = raw.iloc[:40, 0].astype(str).str.strip().str.lower()
    hits = first[first.isin([lab.lower() for lab in labels])]
    if hits.empty:
        raise ValueError(f"{labels} 행을 찾을 수 없음 -- DataGuide 출력 형식인지 확인")
    return hits.index[0]


def read_dataguide_timeseries(path: Path) -> pd.DataFrame:
    """반환: long 포맷 (date, symbol, symbol_name, item_name, value)"""
    raw = _read_raw(path)
    sym_row = _find_row(raw, LABEL_SYMBOL)
    item_row = _find_row(raw, LABEL_ITEM_NAME)
    try:
        name_row = _find_row(raw, LABEL_SYMBOL_NAME)
    except ValueError:
        name_row = sym_row

    dates = _parse_dates(raw.iloc[:, 0])
    first_data = dates[(dates.index > max(sym_row, item_row)) & dates.notna()].index
    if first_data.empty:
        raise ValueError(f"날짜 행을 찾을 수 없음: {path.name}")
    body = raw.iloc[first_data[0]:]
    body_dates = _parse_dates(body.iloc[:, 0])

    frames = []
    for col in range(1, raw.shape[1]):
        sym = raw.iat[sym_row, col]
        if pd.isna(sym) or str(sym).strip() == "":
            continue
        frames.append(pd.DataFrame({
            "date": body_dates.values,
            "symbol": str(sym).strip(),
            "symbol_name": str(raw.iat[name_row, col]).strip(),
            "item_name": str(raw.iat[item_row, col]).strip(),
            "value": body.iloc[:, col].values,
        }))
    out = pd.concat(frames, ignore_index=True)
    return out[out["date"].notna() & (out["date"] <= DATA_END)]


def _classify(item_name: str, rules) -> str | None:
    for field, keys in rules:
        if any(k.lower() in item_name.lower() for k in keys):
            return field
    return None


def _load_prefix(prefix: str) -> pd.DataFrame:
    paths = sorted(p for p in DG_DIR.glob(f"{prefix}*") if p.suffix.lower() in (".xlsx", ".xlsm", ".xls", ".csv"))
    if not paths:
        raise FileNotFoundError(f"{DG_DIR}에 {prefix}* 파일이 없음")
    long = pd.concat([read_dataguide_timeseries(p) for p in paths], ignore_index=True)
    print(f"[{prefix}] 파일 {len(paths)}개, 인식된 항목: {sorted(long['item_name'].unique())}")
    return long


def _ticker(symbol: str) -> str:
    s = symbol.strip()
    return s[1:] if s[:1].upper() == "A" and s[1:].isdigit() else s


def _to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def load_prices() -> pd.DataFrame:
    """반환: (date, ticker, Open, High, Low, Close, Volume) -- feature_engineering 컬럼명에 맞춤"""
    long = _load_prefix("prices_")
    long["field"] = long["item_name"].map(lambda n: _classify(n, ITEM_RULES))
    unknown = long.loc[long["field"].isna(), "item_name"].unique()
    if len(unknown):
        print(f"  경고: 매핑 안 된 항목 무시 -- {list(unknown)}")
    long = long[long["field"].isin(["open", "high", "low", "close", "volume"])]
    long["ticker"] = long["symbol"].map(_ticker)
    long["value"] = _to_number(long["value"])
    wide = long.pivot_table(index=["date", "ticker"], columns="field", values="value", aggfunc="last")
    wide = wide.rename(columns=str.capitalize).reset_index()
    missing = {"Open", "High", "Low", "Close", "Volume"} - set(wide.columns)
    if missing:
        raise ValueError(f"가격 파일에 없는 필드: {missing} -- ITEM_RULES 확인")
    wide = wide.dropna(subset=["Close"])
    wide = wide[wide["Close"] > 0]
    print(f"  가격: 종목 {wide['ticker'].nunique()}개, {wide['date'].min().date()} ~ {wide['date'].max().date()}")
    return wide.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_membership() -> pd.DataFrame:
    """반환: (date, ticker, member: bool) -- export 빈도 그대로 (일별/월별)"""
    long = _load_prefix("membership_")
    long["ticker"] = long["symbol"].map(_ticker)
    v = long["value"].astype(str).str.strip().str.lower()
    long["member"] = v.isin(MEMBER_TRUE) | (_to_number(long["value"]).fillna(0) > 0)
    out = long[["date", "ticker", "member"]].drop_duplicates(["date", "ticker"], keep="last")
    per_date = out.groupby("date")["member"].sum()
    print(f"  편입여부: 날짜당 편입 종목 수 중앙값 {per_date.median():.0f} "
          f"(최소 {per_date.min():.0f}, 최대 {per_date.max():.0f}) -- 200 근처여야 정상")
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_indices() -> pd.DataFrame:
    """반환: date 인덱스, 컬럼 kospi / kospi200 (종가)"""
    long = _load_prefix("index_")
    long["field"] = long["symbol_name"].map(lambda n: _classify(n, INDEX_RULES))
    long["value"] = _to_number(long["value"])
    wide = long.dropna(subset=["field"]).pivot_table(index="date", columns="field", values="value", aggfunc="last")
    for col in ("kospi", "kospi200"):
        if col not in wide.columns:
            raise ValueError(f"지수 파일에서 {col}를 못 찾음 -- Symbol Name: {long['symbol_name'].unique()}")
    return wide.sort_index().dropna()


def _read_cross_section(path: Path) -> pd.Series:
    """특정시점 형식: '코드' 머리글 행 아래로 (코드, 코드명, 값...) -- 마지막 열을 값으로 씀."""
    raw = _read_raw(path)
    head = _find_row(raw, LABEL_SYMBOL)
    print(f"[sector_] {path.name}: 특정시점 형식, 항목 '{raw.iat[head, raw.shape[1] - 1]}'")
    body = raw.iloc[head + 1:]
    body = body[body.iloc[:, 0].notna()]
    return pd.Series(body.iloc[:, -1].values, index=body.iloc[:, 0].astype(str).map(_ticker))


def load_sectors() -> pd.Series:
    """
    반환: ticker -> 섹터명. 시계열 형식이면 종목별 마지막 유효값, 특정시점 형식이면 그 값.

    [주의] 특정시점 'Current'로 뽑으면 합병·상장폐지 종목은 값이 비어 있음 (현재 상장 종목만
    분류가 있음). 그 종목들이 바로 생존편향 제거용으로 넣은 종목이라 UNKNOWN으로 두면 안 됨 --
    월간 시계열로 뽑아서 종목별 마지막 값을 쓰는 게 맞음.
    """
    paths = sorted(p for p in DG_DIR.glob("sector_*") if p.suffix.lower() in (".xlsx", ".xlsm", ".xls", ".csv"))
    if not paths:
        raise FileNotFoundError(f"{DG_DIR}에 sector_* 파일이 없음")
    parts = []
    for p in paths:
        try:
            long = read_dataguide_timeseries(p)
            long["ticker"] = long["symbol"].map(_ticker)
            long = long[long["value"].notna() & (long["value"].astype(str).str.strip() != "")]
            parts.append(long.sort_values("date").groupby("ticker")["value"].last())
        except ValueError:          # 아이템명 행/날짜 행이 없으면 특정시점 형식
            parts.append(_read_cross_section(p))
    s = pd.concat(parts)
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].astype(str).str.strip()
    s = s[(s != "") & (~s.str.lower().isin(["nan", "none"]))]
    s = s.map(lambda v: FGSC_NAMES.get(v, v))
    counts = s.value_counts()
    print(f"  섹터: {len(counts)}개, 종목 {len(s)}개 -- 상위: {counts.head(5).to_dict()}")
    if counts.iloc[0] / len(s) > 0.4:
        print(f"  경고: 1위 섹터 '{counts.index[0]}'가 {counts.iloc[0] / len(s):.0%} -- G5가 사실상 "
              f"거래 절반을 빼는 검사가 됨. WICS 대분류(10~11개 섹터)인지 확인")
    return s


def membership_daily(membership: pd.DataFrame, ticker: str, dates: pd.DatetimeIndex) -> pd.Series:
    """
    편입여부를 종목의 거래일에 맞춤. 월별 export면 해당 월 관측값을 다음 관측 전까지 유지(ffill).
    첫 관측 이전은 False. 과거 값만 앞으로 채우므로 미래 정보 없음.
    """
    m = membership.loc[membership["ticker"] == ticker].set_index("date")["member"].sort_index()
    if m.empty:
        return pd.Series(False, index=dates)
    m = m.astype(float)   # bool 그대로 reindex하면 object가 돼서 ffill 때 FutureWarning
    return m.reindex(m.index.union(dates)).ffill().reindex(dates).fillna(0.0).astype(bool)