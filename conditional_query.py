# conditional_query.py
import pandas as pd
from data_cache import get_all_tickers_data_for_date, TICKER_INFO

def find_stocks_by_daily_change(date: str, change_type: str, market: str = None) -> list[str]:
    """
    특정일에 시가 대비 종가가 상승 또는 하락으로 마감한 종목을 찾습니다.
    """
    data = get_all_tickers_data_for_date(date, days_before=1, market=market)
    results = []
    target_date = pd.to_datetime(date)

    for ticker, df in data.items():
        if target_date in df.index:
            row = df.loc[target_date]
            price_change = row['Close'] - row['Open']
            if (change_type == 'increase' and price_change > 0) or \
               (change_type == 'decrease' and price_change < 0):
                results.append(TICKER_INFO[ticker]['company_name'])
    return results

def find_stocks_by_price_range(date: str, min_price: int, max_price: int = None, market: str = None) -> list[str]:
    """
    특정일에 종가가 주어진 가격 범위 내에 있는 종목을 찾습니다.
    """
    data = get_all_tickers_data_for_date(date, days_before=1, market=market)
    results = []
    target_date = pd.to_datetime(date)
    
    for ticker, df in data.items():
        if target_date in df.index:
            price = df.loc[target_date]['Close']
            if max_price:
                if min_price <= price <= max_price:
                    results.append(TICKER_INFO[ticker]['company_name'])
            else:
                if price >= min_price:
                    results.append(TICKER_INFO[ticker]['company_name'])
    return results

def find_stocks_by_volume_surge_vs_yesterday(date: str, threshold_percent: float, market: str = None) -> list[dict]:
    """
    전일 대비 거래량이 특정 비율(%) 이상 급증한 종목을 찾습니다.
    """
    data = get_all_tickers_data_for_date(date, days_before=5, market=market) # 영업일 고려 5일 전 데이터 로드
    results = []
    target_date = pd.to_datetime(date)

    for ticker, df in data.items():
        if target_date in df.index:
            today_index = df.index.get_loc(target_date)
            if today_index > 0:
                yesterday_volume = df.iloc[today_index - 1]['Volume']
                today_volume = df.iloc[today_index]['Volume']
                
                if yesterday_volume > 0:
                    increase_rate = (today_volume / yesterday_volume) * 100
                    if increase_rate >= threshold_percent:
                        results.append({
                            "name": TICKER_INFO[ticker]['company_name'],
                            "increase_rate": round(increase_rate, 2)
                        })
    return results

def find_stocks_by_absolute_volume(date: str, min_volume: int, market: str = None) -> list[dict]:
    """
    특정일에 거래량이 주어진 값 이상인 종목을 찾습니다.
    """
    data = get_all_tickers_data_for_date(date, days_before=1, market=market)
    results = []
    target_date = pd.to_datetime(date)

    for ticker, df in data.items():
        if target_date in df.index:
            volume = df.loc[target_date]['Volume']
            if volume >= min_volume:
                results.append({
                    "name": TICKER_INFO[ticker]['company_name'],
                    "volume": int(volume)
                })
    
    return sorted(results, key=lambda x: x['volume'], reverse=True)

def find_stocks_by_increase_and_volume(date: str, market: str = None) -> list[str]:
    """
    특정일에 상승 마감하고, 전일 대비 거래량도 증가한 종목을 찾습니다.
    """
    data = get_all_tickers_data_for_date(date, days_before=5, market=market)
    results = []
    target_date = pd.to_datetime(date)

    for ticker, df in data.items():
        if target_date in df.index:
            today_index = df.index.get_loc(target_date)
            if today_index > 0:
                today = df.iloc[today_index]
                yesterday = df.iloc[today_index - 1]
                
                is_price_increase = today['Close'] > today['Open']
                is_volume_increase = today['Volume'] > yesterday['Volume']
                
                if is_price_increase and is_volume_increase:
                    results.append(TICKER_INFO[ticker]['company_name'])
    return results