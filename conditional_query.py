# conditional_query.py
import pandas as pd
import datetime
import logging
from typing import Optional, List, Dict, Any
from data_cache import get_all_tickers_data, get_stock_data, TICKER_INFO

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API 에러 방지를 위한 최대 결과 개수 제한
MAX_RESULTS = 50

def _find_actual_trading_day(
    date_str: str, all_data: Dict[str, pd.DataFrame]
) -> Optional[pd.Timestamp]:
    """
    입력된 날짜가 거래일이 아닐 경우, 가장 가까운 이전 거래일을 반환합니다.
    """
    trading_days = sorted(
        {ts for df in all_data.values() for ts in getattr(df, 'index', [])}
    )
    if not trading_days:
        return None

    target = pd.to_datetime(date_str).tz_localize(None)
    actual = pd.DatetimeIndex(trading_days).asof(target)
    if pd.isna(actual):
        return None

    if actual.date() != target.date():
        logger.info(f"'{date_str}'는 거래일이 아님 → '{actual.date()}'로 대체")
    return actual


def _safe_extract_value(value: Any) -> float:
    """
    pandas Series나 다른 형태의 값을 안전하게 float로 변환합니다.
    """
    if hasattr(value, 'iloc'):
        value = value.iloc[0]
    return float(value)


def _get_company_name(ticker: str) -> str:
    """
    티커로부터 회사명을 안전하게 가져옵니다.
    """
    return TICKER_INFO.get(ticker, {}).get('company_name', ticker)

def find_stocks_by_price_range(
    date: str,
    min_price: int,
    max_price: Optional[int] = None,
    market: Optional[str] = None
) -> Dict[str, Any]:
    """
    특정일에 종가가 주어진 가격 범위 내에 있는 종목을 찾습니다.
    """
    start = date
    end = (pd.to_datetime(date) + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    all_data = get_all_tickers_data(start, end, market)
    actual = _find_actual_trading_day(date, all_data)
    if not actual:
        return {"total_count": 0, "results": []}

    results: List[Dict[str, Any]] = []
    for ticker, df in all_data.items():
        df = df.sort_index()
        if actual not in df.index:
            continue
        price = _safe_extract_value(df.loc[actual, 'Close'])
        if price >= min_price and (max_price is None or price <= max_price):
            results.append({
                "ticker": ticker,
                "name": _get_company_name(ticker),
                "price": round(price, 2),
            })

    sorted_results = sorted(results, key=lambda x: x['price'], reverse=True)
    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:MAX_RESULTS]
    }


def find_stocks_by_volume_surge_vs_yesterday(
    date: str,
    threshold_percent: float,
    market: Optional[str] = None
) -> Dict[str, Any]:
    """
    전일 대비 거래량이 특정 비율 이상 급증한 종목을 찾습니다.
    """
    start = (pd.to_datetime(date) - datetime.timedelta(days=5)).strftime('%Y-%m-%d')
    end = (pd.to_datetime(date) + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    all_data = get_all_tickers_data(start, end, market)
    actual = _find_actual_trading_day(date, all_data)
    if not actual:
        return {"total_count": 0, "results": []}

    results: List[Dict[str, Any]] = []
    for ticker, df in all_data.items():
        df = df.sort_index()
        if actual not in df.index:
            continue
        idx = df.index.get_loc(actual)
        if idx == 0:
            continue
        y_vol = _safe_extract_value(df.iloc[idx - 1]['Volume'])
        t_vol = _safe_extract_value(df.iloc[idx]['Volume'])
        if y_vol <= 0:
            continue
        # 전일 대비 증가율이므로 (현재-과거)/과거 * 100
        rate = (t_vol - y_vol) / y_vol * 100
        if rate >= threshold_percent:
            results.append({
                "ticker": ticker,
                "name": _get_company_name(ticker),
                "increase_rate": round(rate, 2),
                "yesterday_volume": int(y_vol),
                "today_volume": int(t_vol),
            })

    sorted_results = sorted(results, key=lambda x: x['increase_rate'], reverse=True)
    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:MAX_RESULTS]
    }


def find_stocks_by_absolute_volume(
    date: str,
    min_volume: int,
    market: Optional[str] = None
) -> Dict[str, Any]:
    """
    특정일에 거래량이 주어진 값 이상인 종목을 찾습니다.
    """
    start = date
    end = (pd.to_datetime(date) + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    all_data = get_all_tickers_data(start, end, market)
    actual = _find_actual_trading_day(date, all_data)
    if not actual:
        return {"total_count": 0, "results": []}

    results: List[Dict[str, Any]] = []
    for ticker, df in all_data.items():
        df = df.sort_index()
        if actual not in df.index:
            continue
        vol = _safe_extract_value(df.loc[actual, 'Volume'])
        if vol >= min_volume:
            results.append({
                "ticker": ticker,
                "name": _get_company_name(ticker),
                "volume": int(vol),
            })

    sorted_results = sorted(results, key=lambda x: x['volume'], reverse=True)
    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:MAX_RESULTS]
    }


def find_stocks_by_increase_and_volume(
    date: str,
    market: Optional[str] = None
) -> Dict[str, Any]:
    """
    전일 대비 상승 마감하고 전일 대비 거래량도 증가한 종목을 찾습니다.
    """
    start = (pd.to_datetime(date) - datetime.timedelta(days=5)).strftime('%Y-%m-%d')
    end = (pd.to_datetime(date) + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    all_data = get_all_tickers_data(start, end, market)
    actual = _find_actual_trading_day(date, all_data)
    if not actual:
        return {"total_count": 0, "results": []}

    results: List[Dict[str, Any]] = []
    for ticker, df in all_data.items():
        df = df.sort_index()
        if actual not in df.index:
            continue
        idx = df.index.get_loc(actual)
        if idx == 0:
            continue
            
        today_close = _safe_extract_value(df.iloc[idx]['Close'])
        yesterday_close = _safe_extract_value(df.iloc[idx - 1]['Close'])
        
        t_vol = _safe_extract_value(df.iloc[idx]['Volume'])
        y_vol = _safe_extract_value(df.iloc[idx - 1]['Volume'])
        
        if y_vol <= 0 or yesterday_close <= 0:
            continue
            
        # 전일 대비 종가 상승 및 거래량 증가 조건
        if today_close > yesterday_close and t_vol > y_vol:
            price_pct = (today_close - yesterday_close) / yesterday_close * 100
            vol_pct = (t_vol - y_vol) / y_vol * 100
            results.append({
                "ticker": ticker,
                "name": _get_company_name(ticker),
                "price_change_percent": round(price_pct, 2),
                "volume_increase_percent": round(vol_pct, 2),
                "yesterday_close": round(yesterday_close, 2),
                "today_close": round(today_close, 2),
                "today_volume": int(t_vol),
            })
            
    sorted_results = sorted(results, key=lambda x: x['price_change_percent'], reverse=True)
    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:MAX_RESULTS]
    }

def find_stocks_by_price_and_volume_change(
    date: str,
    number_1: float, # 최소 등락률(%)
    number_2: float, # 최소 거래량 증가율(%)
    market: Optional[str] = None
) -> Dict[str, Any]:
    """
    (신규) 전일 대비 등락률과 거래량 증가율이 모두 특정 기준 이상인 종목을 찾습니다.
    """
    min_price_change_percent = number_1
    min_volume_increase_percent = number_2

    start = (pd.to_datetime(date) - datetime.timedelta(days=5)).strftime('%Y-%m-%d')
    end = (pd.to_datetime(date) + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    all_data = get_all_tickers_data(start, end, market)
    actual = _find_actual_trading_day(date, all_data)
    if not actual:
        return {"total_count": 0, "results": []}

    results: List[Dict[str, Any]] = []
    for ticker, df in all_data.items():
        df = df.sort_index()
        if actual not in df.index:
            continue
        
        idx = df.index.get_loc(actual)
        if idx == 0:
            continue

        today_row = df.iloc[idx]
        yesterday_row = df.iloc[idx - 1]

        today_close = _safe_extract_value(today_row['Close'])
        yesterday_close = _safe_extract_value(yesterday_row['Close'])
        
        today_volume = _safe_extract_value(today_row['Volume'])
        yesterday_volume = _safe_extract_value(yesterday_row['Volume'])
        
        if yesterday_close <= 0 or yesterday_volume <= 0:
            continue

        price_change_pct = (today_close - yesterday_close) / yesterday_close * 100
        volume_increase_pct = (today_volume - yesterday_volume) / yesterday_volume * 100

        # 두 가지 조건(가격, 거래량)을 모두 만족하는지 확인
        if price_change_pct >= min_price_change_percent and volume_increase_pct >= min_volume_increase_percent:
            results.append({
                "ticker": ticker,
                "name": _get_company_name(ticker),
                "price_change_percent": round(price_change_pct, 2),
                "volume_increase_percent": round(volume_increase_pct, 2),
                "today_close": round(today_close, 2),
                "today_volume": int(today_volume),
            })

    # 가격 변화율 순으로 정렬
    sorted_results = sorted(results, key=lambda x: x['price_change_percent'], reverse=True)
    
    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:MAX_RESULTS]
    }

def find_stocks_by_daily_change(
    date: str,
    change_type: str,
    market: Optional[str] = None
) -> Dict[str, Any]:
    """
    특정일에 상승 또는 하락 마감한 종목을 찾습니다.
    """
    start = (pd.to_datetime(date) - datetime.timedelta(days=5)).strftime('%Y-%m-%d')
    end = (pd.to_datetime(date) + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    all_data = get_all_tickers_data(start, end, market)
    actual = _find_actual_trading_day(date, all_data)
    if not actual:
        return {"total_count": 0, "results": []}

    results: List[Dict[str, Any]] = []
    for ticker, df in all_data.items():
        df = df.sort_index()
        if actual not in df.index:
            continue

        idx = df.index.get_loc(actual)
        if idx == 0:
            continue

        today_close = _safe_extract_value(df.iloc[idx]['Close'])
        yesterday_close = _safe_extract_value(df.iloc[idx - 1]['Close'])

        if yesterday_close <= 0:
            continue
        
        change_pct = (today_close - yesterday_close) / yesterday_close * 100
        
        condition_met = False
        if change_type == 'increase' and today_close > yesterday_close:
            condition_met = True
        elif change_type == 'decrease' and today_close < yesterday_close:
            condition_met = True

        if condition_met:
            results.append({
                "ticker": ticker,
                "name": _get_company_name(ticker),
                "change_percent": round(change_pct, 2),
                "today_close": round(today_close, 2),
            })

    sorted_results = sorted(results, key=lambda x: x['change_percent'], reverse=True)
    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:MAX_RESULTS]
    }


def get_stock_summary(
    date: str,
    ticker: str,
    market: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    특정 종목의 일별 요약 정보를 반환합니다.
    """
    start = (pd.to_datetime(date) - datetime.timedelta(days=5)).strftime('%Y-%m-%d')
    end = (pd.to_datetime(date) + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    df = get_stock_data(ticker, start, end)
    if df.empty:
        return None

    actual = _find_actual_trading_day(date, {ticker: df})
    if not actual or actual not in df.index:
        return None

    df = df.sort_index()
    today = df.loc[actual]
    summary: Dict[str, Any] = {
        "ticker": ticker,
        "name": _get_company_name(ticker),
        "date": actual.strftime('%Y-%m-%d'),
        "open": round(_safe_extract_value(today['Open']), 2),
        "high": round(_safe_extract_value(today['High']), 2),
        "low": round(_safe_extract_value(today['Low']), 2),
        "close": round(_safe_extract_value(today['Close']), 2),
        "volume": int(_safe_extract_value(today['Volume'])),
    }

    idx = df.index.get_loc(actual)
    if idx > 0:
        prev = df.iloc[idx - 1]
        prev_close = _safe_extract_value(prev['Close'])
        prev_vol = _safe_extract_value(prev['Volume'])
        if prev_close > 0:
            diff = summary['close'] - prev_close
            summary['price_change'] = round(diff, 2)
            summary['price_change_percent'] = round(diff / prev_close * 100, 2)
            summary['yesterday_close'] = round(prev_close, 2)
        if prev_vol > 0:
            vol_diff_pct = (summary['volume'] - prev_vol) / prev_vol * 100
            summary['volume_change_percent'] = round(vol_diff_pct, 2)
            summary['yesterday_volume'] = int(prev_vol)

    return summary