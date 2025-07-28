import pandas as pd
import math
import yfinance as yf
from typing import Optional
from data_cache import get_krx_market_data, get_all_tickers_data, get_stock_data
TICKER_INFO = get_krx_market_data()
COMPANY_NAME_TO_TICKER = {info['company_name']: ticker for ticker, info in TICKER_INFO.items()}
def _find_actual_trading_day(df: pd.DataFrame, target: pd.Timestamp) -> Optional[pd.Timestamp]:
    """df.index 중 target 이하의 가장 가까운 날짜를 반환합니다."""
    if target in df.index:
        return target
    earlier = df.index[df.index < target]
    return earlier.max() if not earlier.empty else None

def get_stock_price(ticker: str, date: str, price_type: str) -> Optional[dict]:
    """
    1) 개별 종목 가격 조회: 시가/open, 종가/close, 고가/high, 저가/low 중 하나
    """
    dt = pd.to_datetime(date)
    df = get_stock_data(ticker,
                        (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                        (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    if df.empty: 
        return None

    actual = _find_actual_trading_day(df, dt)
    if actual is None:
        return None

    col_map = {"open":"Open", "close":"Close", "high":"High", "low":"Low"}
    col = col_map.get(price_type.lower())
    if col is None:
        raise ValueError("price_type은 'open', 'close', 'high', 'low' 중 하나여야 합니다.")

    return {
        "ticker": ticker,
        "date":   actual.strftime("%Y-%m-%d"),
        "price":  float(df.loc[actual, col])
    }

def get_stock_change_rate(ticker: str, date: str) -> Optional[dict]:
    """
    개별 종목 등락률 조회 (전일 대비 %)
    """
    dt = pd.to_datetime(date)
    # 충분히 넉넉한 범위 로드
    df = get_stock_data(
        ticker,
        (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
        (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    )
    if df.empty:
        return None

    # 실제 거래일 찾기
    today = _find_actual_trading_day(df, dt)
    if today is None:
        return None
    prev_days = df.index[df.index < today]
    if prev_days.empty:
        return None
    yesterday = prev_days.max()

    # 스칼라 값으로 추출
    close_t = float(df.loc[today, "Close"])
    close_y = float(df.loc[yesterday, "Close"])

    # 등락률 계산 (Python float)
    pct = (close_t - close_y) / close_y * 100

    return {
        "ticker":     ticker,
        "date":       today.strftime("%Y-%m-%d"),
        "change_pct": pct  # 이미 float
    }


def get_market_index(index_symbol: str, date: str) -> Optional[dict]:
    """
    3) 시장 지수 값 조회 (예: '^KS11' for KOSPI)
    """
    dt = pd.to_datetime(date)
    df = yf.download(index_symbol,
                     (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                     (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                     progress=False)
    if df.empty:
        return None
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    actual = _find_actual_trading_day(df, dt)
    if actual is None:
        return None

    return {
        "index": index_symbol,
        "date":  actual.strftime("%Y-%m-%d"),
        "value": float(df.loc[actual, "Close"])
    }

def get_transaction_amount(date: str, market: Optional[str]=None) -> dict:
    """
    4) 전체/개별 시장 거래대금 조회
       - 거래대금 = 종가 * 거래량 합계
    """
    all_data = get_all_tickers_data(date, date, market)
    total_amount = sum(
        float(df.iloc[-1]["Close"]) * float(df.iloc[-1]["Volume"])
        for df in all_data.values()
    )
    return {
        "market": market or "ALL",
        "date":   pd.to_datetime(date).strftime("%Y-%m-%d"),
        "amount": total_amount
    }

def get_traded_stock_count(date: str, market: str | None = None) -> dict:
    """
    5) 거래된 종목 수 조회
      - date: YYYY-MM-DD
      - market: "KOSPI" or "KOSDAQ" (선택)
    """
    # market 인자를 넘겨줍니다!
    all_data = get_all_tickers_data(date, date, market)
    return {
        "date":  pd.to_datetime(date).strftime("%Y-%m-%d"),
        "market": market or "ALL",
        "count": len(all_data)
    }

def get_rising_stock_count(date: str, market: str | None = None) -> dict:
    """
    6) 상승 종목 수 조회
       - date: YYYY-MM-DD
       - market: "KOSPI" or "KOSDAQ" (선택, 없으면 전체)
    """
    target = pd.to_datetime(date).strftime("%Y-%m-%d")
    all_data = get_all_tickers_data(target, target, market)
    cnt = sum(
        1
        for df in all_data.values()
        if not df.empty and
           float(df[df.index.strftime("%Y-%m-%d") == target]["Close"].iloc[0]) >
           float(df[df.index.strftime("%Y-%m-%d") == target]["Open"].iloc[0])
    )
    return {
        "date":   target,
        "market": market or "ALL",
        "count":  cnt
    }

def get_falling_stock_count(date: str, market: str | None = None) -> dict:
    """
    7) 하락 종목 수 조회
       - date: YYYY-MM-DD
       - market: "KOSPI" or "KOSDAQ" (선택, 없으면 전체)
    """
    target = pd.to_datetime(date).strftime("%Y-%m-%d")
    all_data = get_all_tickers_data(target, target, market)
    cnt = sum(
        1
        for df in all_data.values()
        if not df.empty and
           float(df[df.index.strftime("%Y-%m-%d") == target]["Close"].iloc[0]) <
           float(df[df.index.strftime("%Y-%m-%d") == target]["Open"].iloc[0])
    )
    return {
        "date":   target,
        "market": market or "ALL",
        "count":  cnt
    }

def get_top_n_by_change(
    date: str,
    change_type: str = "rise",
    n: int = 10,
    market: str | None = None
) -> list[dict]:
    """
    상승률/하락률 TOP-N 종목 랭킹
      - date (YYYY-MM-DD)
      - change_type: "rise" 또는 "fall"
      - number_1 (상위 N값, 기본 10)
      - market (선택, "KOSPI"|"KOSDAQ")
    """
    target = pd.to_datetime(date).strftime("%Y-%m-%d")
    data = get_all_tickers_data(target, target, market)

    rows: list[tuple[str, float]] = []
    for ticker, df in data.items():
        # 해당 날짜 데이터만 필터
        df_day = df[df.index.strftime("%Y-%m-%d") == target]
        if df_day.empty:
            continue

        # 첫 번째(유일한) 행을 가져와 스칼라로 변환
        row = df_day.iloc[0]
        open_val  = float(row["Open"])
        close_val = float(row["Close"])

        # NaN 또는 zero 방어
        if math.isnan(open_val) or math.isnan(close_val) or open_val == 0.0:
            continue

        pct = (close_val - open_val) / open_val * 100
        rows.append((ticker, pct))

    # 정렬 (rise → 내림차순, fall → 오름차순)
    rows.sort(key=lambda x: x[1], reverse=(change_type=="rise"))

    # 상위 N개 결과 포맷
    return [
        {
            "ticker":       t,
            "company_name": TICKER_INFO[t]["company_name"],
            "change_pct":   pct
        }
        for t, pct in rows[:n]
    ]
def get_top_n_by_volume(date: str, n: int=10) -> list[dict]:
    """
    10) 거래량 TOP-N 랭킹
    """
    data = get_all_tickers_data(date, date)
    ranked = sorted(
        [(t, float(df.iloc[-1]["Volume"])) for t, df in data.items()],
        key=lambda x: x[1],
        reverse=True
    )[:n]

    return [
        {
            "ticker":       t,
            "company_name": TICKER_INFO[t]["company_name"],
            "volume":       vol
        }
        for t, vol in ranked
    ]

# simple_query.py 에서

def get_top_n_by_price(
    date: str,
    n: int = 10,
    market: str | None = None
) -> list[dict]:
    """
    11) 가격(종가) TOP-N 랭킹 (“가장 비싼 종목” 포함)
       - date: YYYY-MM-DD
       - number_1 (n): 상위 N개
       - market: "KOSPI" or "KOSDAQ" (선택)
    """
    target = pd.to_datetime(date).strftime("%Y-%m-%d")
    # market 파라미터 전달!
    data = get_all_tickers_data(target, target, market)

    rows = []
    for ticker, df in data.items():
        # 정확히 그 날짜의 한 행만 남기기
        df_day = df[df.index.strftime("%Y-%m-%d") == target]
        if df_day.empty:
            continue

        price = float(df_day["Close"].iloc[0])
        rows.append((ticker, price))

    # 내림차순 정렬 후 상위 N개
    rows.sort(key=lambda x: x[1], reverse=True)
    top_n = rows[:n]

    return [
        {
            "ticker":       t,
            "company_name": TICKER_INFO[t]["company_name"],
            "close_price":  p
        }
        for t, p in top_n
    ]
