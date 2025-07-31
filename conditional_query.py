# conditional_query.py
import pandas as pd
import datetime
import logging
import yfinance as yf
from typing import Optional, List, Dict, Any
from data_cache import get_all_tickers_data, get_stock_data, TICKER_INFO
from signal_query import find_price_change_stocks
from single_query import get_index_change_rate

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


def find_volume_change_stocks(
    date: str,
    change_type: str,
    market: Optional[str] = None,
    top_n: int = 100,
    percentage_threshold: float = 0.0,
) -> Dict[str, Any]:
    """
    전일 대비 거래량 변화율이 특정 조건을 만족하는 종목을 찾습니다.
    (증가/감소 조건 모두 처리 가능)
    """
    start = (pd.to_datetime(date) - datetime.timedelta(days=10)).strftime('%Y-%m-%d')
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

        today_volume = _safe_extract_value(df.iloc[idx]['Volume'])
        yesterday_volume = _safe_extract_value(df.iloc[idx - 1]['Volume'])

        if yesterday_volume <= 0:
            continue

        change_pct = ((today_volume - yesterday_volume) / yesterday_volume) * 100

        condition_met = False
        if change_type == 'increase' and change_pct >= percentage_threshold:
            condition_met = True
        elif change_type == 'decrease' and change_pct <= -abs(percentage_threshold):
            condition_met = True

        if condition_met:
            results.append({
                "ticker": ticker,
                "name": _get_company_name(ticker),
                "volume_change_percent": round(change_pct, 2),
                "today_volume": int(today_volume),
            })

    sort_reverse = (change_type == 'increase')
    sorted_results = sorted(results, key=lambda x: x['volume_change_percent'], reverse=sort_reverse)
    
    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:top_n]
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

def find_stocks_by_combined_conditions(
    date: str,
    price_change_type: str,
    price_threshold: float,
    volume_change_type: str,
    volume_threshold: float,
    market: Optional[str] = None,
    top_n: int = 50
) -> Dict[str, Any]:
    """
    (함수 재사용 방식) 등락률과 거래량 변화율 조건을 모두 만족하는 종목을 찾습니다.
    """
    price_results_list = find_price_change_stocks(
        date=date,
        change_type=price_change_type,
        percentage_threshold=price_threshold,
        market=market,
        top_n=3000
    )
    
    if not price_results_list:
        return {"total_count": 0, "results": []}
    price_data_map = {item['ticker']: item for item in price_results_list}

    volume_results = find_volume_change_stocks(
        date=date,
        change_type=volume_change_type,
        percentage_threshold=volume_threshold,
        market=market,
        top_n=3000
    )
    volume_data_map = {item['ticker']: item for item in volume_results['results']}
    if not volume_data_map:
        return {"total_count": 0, "results": []}

    common_tickers = set(price_data_map.keys()).intersection(set(volume_data_map.keys()))

    final_results = []
    for ticker in common_tickers:
        price_info = price_data_map[ticker]
        volume_info = volume_data_map[ticker]
        
        combined_info = {
            "ticker": ticker,
            "name": price_info.get('name', _get_company_name(ticker)),
            "price_change_percent": price_info.get('change_rate'),
            "volume_change_percent": volume_info.get('volume_change_percent'),
            "today_volume": volume_info.get('today_volume')
        }
        final_results.append(combined_info)

    sort_reverse = (price_change_type == 'increase')
    sorted_results = sorted(final_results, key=lambda x: x.get('price_change_percent', 0) or 0, reverse=sort_reverse)

    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:top_n]
    }

# ▼▼▼ [수정된 함수] ▼▼▼
def get_stock_summary(
    date: str,
    ticker: str,
    market: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    [수정됨] 특정 종목의 시세 정보, 시장 비교, 추천 정보 및 yfinance의 종합 정보를 반환합니다.
    """
    start = (pd.to_datetime(date) - datetime.timedelta(days=10)).strftime('%Y-%m-%d')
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
        if prev_close > 0:
            diff = summary['close'] - prev_close
            summary['price_change_percent'] = round(diff / prev_close * 100, 2)

    stock_market = TICKER_INFO.get(ticker, {}).get('market', 'KOSPI')
    index_symbol = "^KS11" if stock_market == "KOSPI" else "^KQ11"
    index_change_rate_result = get_index_change_rate(index_symbol, date)
    
    if index_change_rate_result is not None:
        rate_value = index_change_rate_result.iloc[0] if isinstance(index_change_rate_result, pd.Series) else index_change_rate_result
        summary['market_index_change_percent'] = round(rate_value, 2)
        summary['market_index_name'] = stock_market

    try:
        yf_ticker = yf.Ticker(ticker)
        
        # [수정] yfinance의 info 객체를 통째로 저장
        summary['yfinance_info'] = yf_ticker.info
        
        recommendations = yf_ticker.recommendations
        if recommendations is not None and not recommendations.empty and 'Action' in recommendations.columns:
            rec_stocks = recommendations[recommendations['Action'].str.contains('up', case=False, na=False)].head(2)
            if not rec_stocks.empty:
                summary['recommendations'] = [
                    _get_company_name(rec_ticker) for rec_ticker in rec_stocks.index if rec_ticker in TICKER_INFO
                ]

    except Exception as e:
        logger.error(f"Error fetching yfinance info/recommendations for {ticker}: {e}")
        summary['yfinance_info'] = {} # 에러 발생 시 빈 딕셔너리
        summary['recommendations'] = []

    return summary