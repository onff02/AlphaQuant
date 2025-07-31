import pandas as pd
import math
import yfinance as yf
from typing import Optional
from data_cache import get_krx_market_data, get_all_tickers_data, get_stock_data

TICKER_INFO = get_krx_market_data()
COMPANY_NAME_TO_TICKER = {info['company_name']: ticker for ticker, info in TICKER_INFO.items()}
def _find_actual_trading_day(date_str: str, all_data: dict[str, pd.DataFrame]) -> pd.Timestamp | None:
    """입력된 날짜와 가장 가까운 이전 거래일을 찾습니다."""
    if not all_data: return None
    
    trading_days_set = set()
    for df in all_data.values():
        if isinstance(df.index, pd.DatetimeIndex):
            trading_days_set.update(df.index)
    
    if not trading_days_set: return None

    all_trading_days = pd.DatetimeIndex(list(trading_days_set)).sort_values()
    target_date = pd.to_datetime(date_str).tz_localize(None)
    actual_date = all_trading_days.asof(target_date)
    
    if pd.isna(actual_date):
        print(f"'{date_str}' 이전의 거래일 데이터를 찾을 수 없습니다.")
        return None

    if target_date.date() != actual_date.date():
        print(f"입력 날짜 '{date_str}'는 거래일이 아닙니다. 가장 가까운 거래일인 '{actual_date.strftime('%Y-%m-%d')}' 기준으로 조회합니다.")
        
    return actual_date
 

def get_stock_price(ticker: str, date: str, price_type: str) -> Optional[dict]:
    """
    1) 개별 종목 가격 조회: 시가/open, 종가/close, 고가/high, 저가/low 중 하나
    """
    # 1) 날짜 파싱 및 범위 지정
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # 2) 데이터 불러오기
    df = get_stock_data(ticker, start_date, end_date)
    if df.empty:
        return None

    # 3) 실제 거래일 찾기 (date_str, all_data)
    actual_date = _find_actual_trading_day(date, {ticker: df})
    if actual_date is None:
        return None

    # 4) 컬럼 매핑 및 가격 추출
    col_map = {"open": "Open", "close": "Close", "high": "High", "low": "Low"}
    col = col_map.get(price_type.lower())
    if col is None:
        raise ValueError("price_type은 'open', 'close', 'high', 'low' 중 하나여야 합니다.")

    return {
        "ticker": ticker,
        "date":   actual_date.strftime("%Y-%m-%d"),
        "price":  float(df.loc[actual_date, col])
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
    today = _find_actual_trading_day(date, {ticker: df})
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


    return {
        "index": index_symbol,
        "date":  dt.strftime("%Y-%m-%d"),
        "value": float(df.loc[date, "Close"])
    }

def get_transaction_amount(date: str, market: Optional[str]=None) -> dict:
    """
    4) 전체/개별 시장 거래대금 조회
       - 거래대금 = 종가 * 거래량 합계
    """
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # 2) 전체/특정 시장 데이터 로드
    all_data = get_all_tickers_data(start_date, end_date, market)
    if not all_data:
        return None

    # 3) 실제 거래일 찾기 (date_str, all_data)
    actual = _find_actual_trading_day(date, all_data)
    if actual is None:
        return None
    all_data = get_all_tickers_data(actual, actual, market)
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
    # 날짜 범위 설정
    dt = pd.to_datetime(date)
    all_data = get_all_tickers_data(
        (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
        (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        market
    )

    # 실제 거래일 찾기
    actual = _find_actual_trading_day(date, all_data)
    if actual is None:
        return {
            "date":  pd.to_datetime(date).strftime("%Y-%m-%d"),
            "market": market or "ALL",
            "count": 0
        }

    # 실제 거래일에 거래된 종목 수 계산
    count = sum(1 for df in all_data.values() if actual in df.index)

    return {
        "date":   actual.strftime("%Y-%m-%d"),
        "market": market or "ALL",
        "count":  count
    }


def get_rising_stock_count(date: str, market: str | None = None) -> dict:
    """
    6) 상승 종목 수 조회
       - date: YYYY-MM-DD
       - market: "KOSPI" or "KOSDAQ" (선택, 없으면 전체)
    """
    # 1) 날짜 파싱 및 범위 지정
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # 2) 전체/특정 시장 데이터 로드
    all_data = get_all_tickers_data(start_date, end_date, market)
    if not all_data:
        return {
            "date":   pd.to_datetime(date).strftime("%Y-%m-%d"),
            "market": market or "ALL",
            "count":  0
        }

    # 3) 실제 거래일 찾기
    actual = _find_actual_trading_day(date, all_data)
    if actual is None:
        return {
            "date":   pd.to_datetime(date).strftime("%Y-%m-%d"),
            "market": market or "ALL",
            "count":  0
        }

    # 4) 상승 종목 수 계산
    cnt = sum(
        1
        for df in all_data.values()
        if actual in df.index
        and float(df.loc[actual, "Close"]) > float(df.loc[actual, "Open"])
    )

    return {
        "date":   actual.strftime("%Y-%m-%d"),
        "market": market or "ALL",
        "count":  cnt
    }

def get_falling_stock_count(date: str, market: str | None = None) -> dict:
    """
    7) 하락 종목 수 조회
       - date: YYYY-MM-DD
       - market: "KOSPI" or "KOSDAQ" (선택, 없으면 전체)
    """
    # 1) 날짜 파싱 및 범위 지정
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # 2) 전체/특정 시장 데이터 로드
    all_data = get_all_tickers_data(start_date, end_date, market)
    if not all_data:
        return {
            "date":   dt.strftime("%Y-%m-%d"),
            "market": market or "ALL",
            "count":  0
        }

    # 3) 실제 거래일 찾기
    actual = _find_actual_trading_day(date, all_data)
    if actual is None:
        return {
            "date":   dt.strftime("%Y-%m-%d"),
            "market": market or "ALL",
            "count":  0
        }

    # 4) 하락 종목 수 계산
    cnt = sum(
        1
        for df in all_data.values()
        if actual in df.index
        and float(df.loc[actual, "Close"]) < float(df.loc[actual, "Open"])
    )

    return {
        "date":   actual.strftime("%Y-%m-%d"),
        "market": market or "ALL",
        "count":  cnt
    }


import math
from typing import Optional
import pandas as pd

from typing import Optional, List, Dict
import math
import pandas as pd

def get_top_n(
    date: str,
    n: int = 10,
    market: Optional[str] = None,
    metric: str = "change",       # "change", "volume", "price"
    change_type: str = "rise"     # only used when metric=="change": "rise" or "fall"
) -> List[Dict]:
    """
    TOP-N 종목 랭킹 통합 함수
      - date: YYYY-MM-DD
      - n: 상위 N개
      - market: "KOSPI"|"KOSDAQ" 또는 None
      - metric: "change" (변화율), "volume" (거래량), "price" (종가)
      - change_type: metric=="change"일 때만 적용, "rise"(상승) 또는 "fall"(하락)
    """
    # 1) 날짜 파싱
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # 2) 전체 종목 데이터 로드
    all_data = get_all_tickers_data(start_date, end_date, market)
    if not all_data:
        return []

    # 3) 실제 거래일 찾기
    actual = _find_actual_trading_day(date, all_data)
    if actual is None:
        return []

    # 4) 지표별 값 계산
    rows = []
    for ticker, df in all_data.items():
        if actual not in df.index:
            continue
        row = df.loc[actual]

        if metric == "change":
            open_v = float(row["Open"])
            close_v = float(row["Close"])
            if open_v == 0 or math.isnan(open_v) or math.isnan(close_v):
                continue
            value = (close_v - open_v) / open_v * 100

        elif metric == "volume":
            value = float(row["Volume"])

        elif metric == "price":
            value = float(row["Close"])

        else:
            raise ValueError(f"Unsupported metric: {metric}")

        rows.append((ticker, value))

    # 5) 정렬 방향 결정
    if metric == "change":
        # 상승률이면 내림차순, 하락률이면 오름차순
        reverse = (change_type == "rise")
    else:
        # volume, price 모두 내림차순으로 상위 N개
        reverse = True

    rows.sort(key=lambda x: x[1], reverse=reverse)

    # 6) 결과 포맷
    result = []
    for ticker, val in rows[:n]:
        base = {
            "ticker":       ticker,
            "company_name": TICKER_INFO[ticker]["company_name"],
        }
        if metric == "change":
            base["change_pct"] = val
        elif metric == "volume":
            base["volume"]     = val
        else:  # price
            base["close_price"] = val

        result.append(base)

    return result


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
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    ticker_a = COMPANY_NAME_TO_TICKER[company_a]
    ticker_b = COMPANY_NAME_TO_TICKER[company_b]

    # 2) 두 종목 데이터 로드
    df_a = get_stock_data(ticker_a, start_date, end_date)
    df_b = get_stock_data(ticker_b, start_date, end_date)
    all_data = {ticker_a: df_a, ticker_b: df_b}

    # 3) 실제 거래일 찾기
    actual = _find_actual_trading_day(date, all_data)
    if actual is None:
        return {"date": date, "metric": metric, "higher": None, company_a: float("nan"), company_b: float("nan")}

    # 4) 지표별 값 추출 함수
    def _get_value(ticker: str) -> float:
        df = all_data[ticker]
        if metric == "close":
            return float(df.loc[actual, "Close"])
        elif metric == "volume":
            return float(df.loc[actual, "Volume"])
        elif metric == "change_pct":
            return get_stock_change_rate(ticker, date)["change_pct"]
        elif metric == "market_cap":
            info = yf.Ticker(ticker).info
            return float(info.get("marketCap") or float("nan"))
        else:
            raise ValueError("metric must be close|volume|change_pct|market_cap")

    val_a = _get_value(ticker_a)
    val_b = _get_value(ticker_b)
    higher = company_a if val_a > val_b else company_b

    return {
        "date":   actual.strftime("%Y-%m-%d"),
        "metric": metric,
        "higher": higher,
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
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    df = yf.download(index_symbol, start_date, end_date, progress=False)
    if df.empty:
        return float("nan")
    df.index = df.index.tz_localize(None) if df.index.tz else df.index

    # 실제 거래일 찾기
    actual = _find_actual_trading_day(date, {index_symbol: df})
    if actual is None:
        return float("nan")
    prev = df.index[df.index < actual].max()
    if pd.isna(prev):
        return float("nan")

    return (df.loc[actual, "Close"] - df.loc[prev, "Close"]) / df.loc[prev, "Close"] * 100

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
    market: Optional[str] = None
) -> dict:
    """
    개별 종목 등락률 vs 동 시장 평균 등락률 비교
    """
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    ticker = COMPANY_NAME_TO_TICKER[company_name]
    mkt = market or TICKER_INFO[ticker]["market"]

    # 1) 개별 종목 등락률
    stock_pct = get_stock_change_rate(ticker, date)["change_pct"]

    # 2) 시장 데이터 로드 및 실제 거래일 찾기
    all_data = get_all_tickers_data(start_date, end_date, mkt)
    actual = _find_actual_trading_day(date, all_data)
    if actual is None:
        market_avg = float("nan")
    else:
        deltas = []
        for df in all_data.values():
            if actual in df.index:
                open_ = float(df.loc[actual, "Open"])
                close = float(df.loc[actual, "Close"])
                if open_ != 0:
                    deltas.append((close - open_) / open_ * 100)
        market_avg = sum(deltas) / len(deltas) if deltas else float("nan")

    return {
        "date":                  date,
        "market":                mkt,
        "stock_change_pct":      stock_pct,
        "market_avg_change_pct": market_avg,
        "above_market":          stock_pct > market_avg
    }
# ---------------------- 5) 거래량 순위 반환 -------------------------------
def get_stock_volume_rank(
    date: str,
    company_name: str,
    market: Optional[str] = None
) -> dict:
    """
    해당 날짜 거래량 순위 (1위가 가장 많음)
    """
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    all_data = get_all_tickers_data(start_date, end_date, market)
    actual = _find_actual_trading_day(date, all_data)
    if actual is None:
        return {"date": date, "market": market or "ALL", "company": company_name, "rank": None}

    volumes = [
        (t, float(df.loc[actual, "Volume"]))
        for t, df in all_data.items()
        if actual in df.index
    ]
    volumes.sort(key=lambda x: x[1], reverse=True)
    ranks = {t: idx + 1 for idx, (t, _) in enumerate(volumes)}

    ticker = COMPANY_NAME_TO_TICKER[company_name]
    return {
        "date":   date,
        "market": market or "ALL",
        "company": company_name,
        "rank":    ranks.get(ticker)
    }

# --------------- 6) 개별 거래량 비중(%) 계산 ------------------------------
def get_stock_volume_share(
    date: str,
    company_name: str,
    market: Optional[str] = None
) -> dict:
    """
    (개별 거래량 / 시장 총 거래량) × 100
    market이 "ALL"이면 KOSPI와 KOSDAQ 모두 합산
    """
    # 날짜 계산
    dt = pd.to_datetime(date)
    start_date = (dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end_date   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # 개별 종목 데이터 가져오기
    ticker = COMPANY_NAME_TO_TICKER[company_name]
    df_stock = get_stock_data(ticker, start_date, end_date)
    actual = _find_actual_trading_day(date, {ticker: df_stock})
    if actual is None or actual not in df_stock.index:
        return {
            "date": date,
            "market": market or "ALL",
            "company": company_name,
            "volume": None,
            "market_total_volume": None,
            "share_pct": float("nan")
        }

    vol_stock = float(df_stock.loc[actual, "Volume"])

    # 전체 시장(또는 ALL)의 거래량 합산
    markets = []
    if market == "ALL":
        markets = ["KOSPI", "KOSDAQ"]
    else:
        markets = [market or TICKER_INFO[ticker]["market"]]

    all_data = {}
    for m in markets:
        # 각 시장별 티커 데이터 가져와 합치기
        data = get_all_tickers_data(start_date, end_date, m)
        all_data.update(data)

    vol_total = sum(
        float(df.loc[actual, "Volume"])
        for df in all_data.values()
        if actual in df.index
    )

    share_pct = (vol_stock / vol_total * 100) if vol_total else float("nan")

    return {
        "date":                date,
        "market":              market or "ALL",
        "company":             company_name,
        "volume":              vol_stock,
        "market_total_volume": vol_total,
        "share_pct":           share_pct
    }
# --- [신규 추가] 시장 지수 등락률 계산을 위한 헬퍼 함수 ---
def get_index_change_rate(index_symbol: str, date: str) -> Optional[float]:
    """지정된 날짜의 시장 지수 등락률(%)을 계산하여 반환합니다."""
    try:
        return _index_change_rate(index_symbol, date)
    except Exception as e:
        print(f"Error calculating index change rate for {index_symbol}: {e}")
        return None