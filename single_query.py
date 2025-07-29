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
import math
import pandas as pd
import yfinance as yf
from typing import Optional

# ----------------------------- 1) 두 종목 비교 -----------------------------
def compare_two_stocks(
    date: str,
    company_a: str,
    company_b: str,
    metric: str = "close"  # close | volume | change_pct | market_cap
) -> dict:
    """
    A·B 두 종목의 특정 지표(가격·거래량·등락률·시총)를 비교해 더 큰 쪽을 반환
    """
    ticker_a = COMPANY_NAME_TO_TICKER[company_a]
    ticker_b = COMPANY_NAME_TO_TICKER[company_b]
    metric = metric.lower()

    def _get_value(ticker: str) -> float:
        if metric == "close":
            return get_stock_price(ticker, date, "close")["price"]
        elif metric == "volume":
            df = get_stock_data(ticker, date, date)
            if df.empty:
                return float("nan")
            return float(df["Volume"].iloc[0])
        elif metric == "change_pct":
            return get_stock_change_rate(ticker, date)["change_pct"]
        elif metric == "market_cap":
            # yfinance 정보 필드 사용 (시장 상황에 따라 None 가능)
            info = yf.Ticker(ticker).info
            return float(info.get("marketCap") or float("nan"))
        else:
            raise ValueError("metric must be close|volume|change_pct|market_cap")

    val_a, val_b = _get_value(ticker_a), _get_value(ticker_b)
    higher = company_a if val_a > val_b else company_b

    return {
        "date":         date,
        "metric":       metric,
        "higher":       higher,
        company_a: val_a,
        company_b: val_b
    }

# -------------------------- 2) 두 지수 값 비교 -----------------------------
def compare_market_index(date: str) -> dict:
    """
    같은 날짜 KOSPI vs KOSDAQ 지수 값 비교 후 더 높은 쪽 반환
    """
    kospi = get_market_index("^KS11", date)["value"]
    kosdaq = get_market_index("^KQ11", date)["value"]
    higher = "KOSPI" if kospi > kosdaq else "KOSDAQ"
    return {"date": date, "higher_index": higher, "KOSPI": kospi, "KOSDAQ": kosdaq}

# -------------- 3) 두 지수 전일 대비 상승률 비교 --------------------------
def _index_change_rate(index_symbol: str, date: str) -> float:
    dt = pd.to_datetime(date)
    df = yf.download(index_symbol,
                     (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                     (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                     progress=False)
    if df.empty:
        return float("nan")
    df.index = df.index.tz_localize(None) if df.index.tz else df.index
    today = df.index[df.index <= dt].max()
    prev  = df.index[df.index < today].max()
    return (df.loc[today, "Close"] - df.loc[prev, "Close"]) / df.loc[prev, "Close"] * 100

def compare_market_change_rate(date: str) -> dict:
    """
    전일 대비 상승률이 더 높은 지수를 반환
    """
    kospi_rate_series  = _index_change_rate("^KS11", date)
    kosdaq_rate_series = _index_change_rate("^KQ11", date)
    kospi_rate  = kospi_rate_series.iloc[0]
    kosdaq_rate = kosdaq_rate_series.iloc[0]
    higher = "KOSPI" if kospi_rate > kosdaq_rate else "KOSDAQ"
    return {"date": date, "higher_change": higher,
            "KOSPI_change_pct": kospi_rate, "KOSDAQ_change_pct": kosdaq_rate}

# ------ 4) 종목 등락률이 시장 평균보다 높은지 여부 -------------------------
def is_stock_change_above_market(
    date: str,
    company_name: str,
    market: Optional[str] = None   # None → 자동으로 그 종목 시장
) -> dict:
    """
    개별 종목 등락률 vs 동 시장 평균 등락률 비교
    """
    ticker = COMPANY_NAME_TO_TICKER[company_name]
    mkt = market or TICKER_INFO[ticker]["market"]
    stock_pct = get_stock_change_rate(ticker, date)["change_pct"]

    # 시장 평균 등락률
    target = pd.to_datetime(date).strftime("%Y-%m-%d")
    data = get_all_tickers_data(target, target, mkt)
    deltas = []
    for df in data.values():
        if df.empty:
            continue
        close_today = float(df["Close"].iloc[0])
        open_today  = float(df["Open"].iloc[0])
        if open_today == 0:
            continue
        deltas.append((close_today - open_today) / open_today * 100)
    market_avg = sum(deltas) / len(deltas) if deltas else float("nan")
    higher = stock_pct > market_avg

    return {"date": date, "market": mkt, "stock_change_pct": stock_pct,
            "market_avg_change_pct": market_avg, "above_market": higher}

# ---------------------- 5) 거래량 순위 반환 -------------------------------
def get_stock_volume_rank(
    date: str,
    company_name: str,
    market: Optional[str] = None
) -> dict:
    """
    해당 날짜 거래량 순위 (1위가 가장 많음)
    """
    target = pd.to_datetime(date).strftime("%Y-%m-%d")
    data = get_all_tickers_data(target, target, market)
    volumes = []
    for t, df in data.items():
        if df.empty:
            continue
        vol = float(df["Volume"].iloc[0])
        volumes.append((t, vol))
    volumes.sort(key=lambda x: x[1], reverse=True)  # 내림차순
    ranks = {t: idx + 1 for idx, (t, _) in enumerate(volumes)}

    ticker = COMPANY_NAME_TO_TICKER[company_name]
    return {"date": date, "market": market or "ALL",
            "company": company_name, "rank": ranks.get(ticker)}

# --------------- 6) 개별 거래량 비중(%) 계산 ------------------------------
def get_stock_volume_share(
    date: str,
    company_name: str,
    market: Optional[str] = None
) -> dict:
    """
    (개별 거래량 / 시장 총 거래량) × 100
    """
    ticker = COMPANY_NAME_TO_TICKER[company_name]
    target = pd.to_datetime(date).strftime("%Y-%m-%d")
    df = get_stock_data(ticker, target, target)
    if df.empty:
        return {"error": "no data"}
    vol_stock = float(df["Volume"].iloc[0])

    # 시장 총 거래량
    all_data = get_all_tickers_data(target, target, market or TICKER_INFO[ticker]["market"])
    vol_total = sum(float(d["Volume"].iloc[0]) for d in all_data.values())
    share_pct = (vol_stock / vol_total) * 100 if vol_total else float("nan")

    return {"date": date, "market": market or "ALL", "company": company_name,
            "volume": vol_stock, "market_total_volume": vol_total, "share_pct": share_pct}

