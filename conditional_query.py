# conditional_query.py
import pandas as pd
import datetime
import logging
from typing import Optional, List, Dict, Any
from data_cache import get_all_tickers_data, get_stock_data, TICKER_INFO
from signal_query import find_price_change_stocks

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
    # 1. 등락률 조건에 맞는 모든 종목을 가져옴 (수정할 수 없는 함수 호출)
    price_results_list = find_price_change_stocks(
        date=date,
        change_type=price_change_type,
        percentage_threshold=price_threshold,
        market=market,
        top_n=3000
    )
    
    # ▼▼▼ [수정됨] 반환된 리스트를 직접 사용하고, None일 경우를 대비합니다. ▼▼▼
    if not price_results_list:
        return {"total_count": 0, "results": []}
    price_data_map = {item['ticker']: item for item in price_results_list}
    # ▲▲▲ [수정 완료] ▲▲▲

    # 2. 거래량 조건에 맞는 모든 종목을 가져옴
    volume_results = find_volume_change_stocks(
        date=date,
        change_type=volume_change_type,
        percentage_threshold=volume_threshold,
        market=market,
        top_n=3000
    )
    # volume_results는 우리가 만든 함수이므로 {'results': [...]} 형식을 따릅니다.
    volume_data_map = {item['ticker']: item for item in volume_results['results']}
    if not volume_data_map:
        return {"total_count": 0, "results": []}

    # 3. 두 조건을 모두 만족하는 종목(교집합)의 Ticker를 찾음
    common_tickers = set(price_data_map.keys()).intersection(set(volume_data_map.keys()))

    # 4. 최종 결과 리스트 생성 (등락률과 거래량 정보 결합)
    final_results = []
    for ticker in common_tickers:
        price_info = price_data_map[ticker]
        volume_info = volume_data_map[ticker]
        
        # ▼▼▼ [수정됨] 실제 반환되는 키 이름에 맞게 수정 ▼▼▼
        combined_info = {
            "ticker": ticker,
            "name": price_info.get('name', _get_company_name(ticker)),
            "price_change_percent": price_info.get('change_rate'), # 'change_percent' -> 'change_rate'
            "volume_change_percent": volume_info.get('volume_change_percent'),
            # 'today_close'는 price_info에 없으므로 제거하거나, volume_info에서 가져올 수 있다면 추가
            "today_volume": volume_info.get('today_volume')
        }
        final_results.append(combined_info)

    # 등락률 기준으로 정렬
    sort_reverse = (price_change_type == 'increase')
    # .get()의 두 번째 인자로 0을 주어 키가 없을 경우를 대비
    sorted_results = sorted(final_results, key=lambda x: x.get('price_change_percent', 0) or 0, reverse=sort_reverse)

    return {
        "total_count": len(sorted_results),
        "results": sorted_results[:top_n]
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