# main.py
# 필요한 라이브러리를 설치합니다.
# pip install "fastapi[all]" uvicorn yfinance pandas scikit-learn pyarrow requests python-dotenv

import os
import datetime
import json
import requests
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
from dotenv import load_dotenv
import io
import re
import uuid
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

def get_price_on_date(ticker: str, date: str) -> dict | None:
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=7)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        df = get_stock_data(ticker, start_date, end_date)
        if df.empty: return None

        actual_date = _find_actual_trading_day(date, {ticker: df})
        if actual_date is None: return None
        
        price = float(df.loc[actual_date, 'Close'])
        return {"ticker": ticker, "date": actual_date.strftime('%Y-%m-%d'), "close_price": price}
    except Exception as e:
        print(f"Error in get_price_on_date: {type(e).__name__} - {e}")
    return None

def find_price_change_stocks(date: str, top_n: int = 100, change_type: str = 'increase', percentage_threshold: float = 0.0, market: str | None = None) -> list[dict] | None:
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=10)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date, market)
        
        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        change_list = []
        for ticker, df in all_data.items():
            if len(df) < 2 or actual_date not in df.index: continue
            
            date_loc = df.index.get_loc(actual_date)
            if date_loc > 0:
                prev_date = df.index[date_loc - 1]
                today_price = float(df.loc[actual_date, 'Close'])
                prev_price = float(df.loc[prev_date, 'Close'])

                if prev_price > 0:
                    change_rate = ((today_price / prev_price) - 1) * 100
                    
                    if change_type == 'increase' and change_rate >= percentage_threshold:
                        change_list.append({"ticker": ticker, "change_rate": round(change_rate, 2)})
                    elif change_type == 'decrease' and change_rate <= -abs(percentage_threshold):
                         change_list.append({"ticker": ticker, "change_rate": round(change_rate, 2)})

        reverse_sort = True if change_type == 'increase' else False
        sorted_list = sorted(change_list, key=lambda x: x['change_rate'], reverse=reverse_sort)
        
        return sorted_list[:top_n]
    except Exception as e:
        print(f"Error in find_price_change_stocks: {type(e).__name__} - {e}")
        return None

def find_rsi_stocks(date: str, top_n: int = 100, rsi_threshold: int = 70, condition: str = 'over', market: str | None = None) -> list[dict] | None:
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date, market)

        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        rsi_stocks = []
        for ticker, df in all_data.items():
            if len(df) < 15: continue

            delta = df['Close'].diff(1)
            
            # --- 올바른 RSI 계산 로직 ---
            # 지수이동평균(EMA)을 사용하여 평균 상승분과 하락분을 계산합니다.
            # Wilder의 RSI 계산법과 일치시키기 위해 adjust=False를 사용합니다.
            gain = delta.where(delta > 0, 0).ewm(alpha=1/14, adjust=False).mean()
            loss = -delta.where(delta < 0, 0).ewm(alpha=1/14, adjust=False).mean()
            # ---------------------------
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))

            if actual_date in df.index:
                rsi_value = float(df.loc[actual_date, 'RSI'])
                if not pd.isna(rsi_value):
                    if condition == 'over' and rsi_value >= rsi_threshold:
                        rsi_stocks.append({"ticker": ticker, "rsi": round(rsi_value, 2)})
                    elif condition == 'under' and rsi_value <= rsi_threshold:
                        rsi_stocks.append({"ticker": ticker, "rsi": round(rsi_value, 2)})
        
        reverse_sort = True if condition == 'over' else False
        sorted_list = sorted(rsi_stocks, key=lambda x: x['rsi'], reverse=reverse_sort)

        return sorted_list[:top_n]
    except Exception as e:
        print(f"Error in find_rsi_stocks: {type(e).__name__} - {e}")
        return None

def find_volume_surge_stocks(date: str, top_n: int = 100, period: int = 20, surge_rate: int = 500, market: str | None = None) -> list[dict] | None:
    try:
        # 이동평균 계산을 위해 충분한 데이터를 로드합니다.
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=period * 2 + 1)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date, market)

        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        surge_stocks = []
        for ticker, df in all_data.items():
            if len(df) < period: continue
            
            df[f'Volume_MA{period}'] = df['Volume'].rolling(window=period).mean()

            if actual_date in df.index:
                volume = float(df.loc[actual_date, 'Volume'])
                volume_ma = float(df.loc[actual_date, f'Volume_MA{period}'])
                
                # 이동평균값이 유효하고 0보다 클 때만 계산
                if not pd.isna(volume_ma) and volume_ma > 0:
                    current_surge_rate = (volume / volume_ma) * 100
                    if current_surge_rate >= surge_rate:
                        surge_stocks.append({
                            "ticker": ticker, 
                            "surge_rate": round(current_surge_rate, 2), 
                            "volume": int(volume)
                        })

        # 급증률이 높은 순서대로 정렬하여 상위 n개 반환
        sorted_list = sorted(surge_stocks, key=lambda x: x['surge_rate'], reverse=True)
        return sorted_list[:top_n]
    except Exception as e:
        print(f"Error in find_volume_surge_stocks: {type(e).__name__} - {e}")
        return None

def find_ma_crossover_stocks(date: str, top_n: int = 100, ma_period: int = 50, percentage_threshold: float = 0.0, market: str | None = None) -> list[dict] | None:
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=ma_period * 2 + 1)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date, market)

        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        result_stocks = []
        for ticker, df in all_data.items():
            if len(df) < ma_period + 1: continue
            df[f'MA{ma_period}'] = df['Close'].rolling(window=ma_period).mean()
            
            if actual_date in df.index:
                date_loc = df.index.get_loc(actual_date)
                if date_loc > 0:
                    prev_date = df.index[date_loc - 1]
                    
                    close_price = float(df.loc[actual_date, 'Close'])
                    ma_price = float(df.loc[actual_date, f'MA{ma_period}'])
                    prev_close_price = float(df.loc[prev_date, 'Close'])
                    prev_ma_price = float(df.loc[prev_date, f'MA{ma_period}'])

                    if not pd.isna(ma_price) and not pd.isna(prev_ma_price):
                        # 조건: 오늘 종가가 MA 위에 있고, 어제 종가는 MA 아래 혹은 같았음
                        if close_price > ma_price * (1 + percentage_threshold / 100) and prev_close_price <= prev_ma_price:
                                result_stocks.append({
                                    "ticker": ticker, 
                                    "close_price": close_price, 
                                    f"ma{ma_period}_price": round(ma_price, 2)
                                })
        return result_stocks[:top_n]
    except Exception as e:
        print(f"Error in find_ma_crossover_stocks: {type(e).__name__} - {e}")
        return None

# --- [개선됨] 이동평균선 위에 있는 종목 (이격도 조건 추가) ---
def find_stocks_above_ma(date: str, ma_period: int, top_n: int = 100, percentage_above: float = 0.0, market: str | None = None) -> list[dict] | None:
    """[개선됨] 종가가 특정 이동평균선보다 특정 % 이상 위에 있는 종목을 찾습니다."""
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=ma_period * 2 + 1)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date, market)

        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        result_stocks = []
        for ticker, df in all_data.items():
            if len(df) < ma_period: continue
            df[f'MA{ma_period}'] = df['Close'].rolling(window=ma_period).mean()

            if actual_date in df.index:
                close_price = float(df.loc[actual_date, 'Close'])
                ma_price = float(df.loc[actual_date, f'MA{ma_period}'])
                
                # [수정] 이격도(%) 조건 추가
                if not pd.isna(ma_price) and close_price >= ma_price * (1 + percentage_above / 100):
                    result_stocks.append({
                        "ticker": ticker,
                        "close_price": close_price,
                        f"ma{ma_period}_price": round(ma_price, 2),
                        "percentage_above": round((close_price / ma_price - 1) * 100, 2)
                    })
        
        # 이격도 높은 순으로 정렬
        sorted_list = sorted(result_stocks, key=lambda x: x['percentage_above'], reverse=True)
        return sorted_list[:top_n]
    except Exception as e:
        print(f"Error in find_stocks_above_ma: {type(e).__name__} - {e}")
        return None

def find_ma_cross_signal(date: str, short_ma: int, long_ma: int, cross_type: str, top_n: int = 100, market: str | None = None) -> list[dict] | None:
    try:
        # 충분한 데이터 확보 (장기 이평선 기준)
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=long_ma * 2 + 1)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date, market)

        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        result_stocks = []
        for ticker, df in all_data.items():
            if len(df) < long_ma + 1: continue

            df[f'MA{short_ma}'] = df['Close'].rolling(window=short_ma).mean()
            df[f'MA{long_ma}'] = df['Close'].rolling(window=long_ma).mean()

            if actual_date in df.index:
                date_loc = df.index.get_loc(actual_date)
                if date_loc > 0:
                    prev_date = df.index[date_loc - 1]

                    # 오늘과 어제의 단기/장기 MA 값 추출
                    short_ma_today = df.loc[actual_date, f'MA{short_ma}']
                    long_ma_today = df.loc[actual_date, f'MA{long_ma}']
                    short_ma_prev = df.loc[prev_date, f'MA{short_ma}']
                    long_ma_prev = df.loc[prev_date, f'MA{long_ma}']

                    if pd.isna(short_ma_today) or pd.isna(long_ma_today) or pd.isna(short_ma_prev) or pd.isna(long_ma_prev):
                        continue

                    # 크로스 조건 확인
                    if cross_type == 'golden' and short_ma_today > long_ma_today and short_ma_prev <= long_ma_prev:
                        result_stocks.append({"ticker": ticker, "signal": "golden_cross", "date": actual_date.strftime('%Y-%m-%d')})
                    elif cross_type == 'dead' and short_ma_today < long_ma_today and short_ma_prev >= long_ma_prev:
                        result_stocks.append({"ticker": ticker, "signal": "dead_cross", "date": actual_date.strftime('%Y-%m-%d')})
        
        return result_stocks[:top_n]
    except Exception as e:
        print(f"Error in find_ma_cross_signal: {type(e).__name__} - {e}")
        return None

# --- [신규] 볼린저 밴드 터치 종목 검색 ---
def find_bollinger_band_touch_stocks(date: str, top_n: int = 100, band: str = 'upper', window: int = 20, std: int = 2, market: str | None = None) -> list[dict] | None:
    """볼린저 밴드 상단 또는 하단에 '고가' 또는 '저가'가 터치한 종목을 찾습니다."""
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=window * 2 + 1)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date, market)

        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        result_stocks = []
        for ticker, df in all_data.items():
            if len(df) < window: continue
            
            df['MA20'] = df['Close'].rolling(window=window).mean()
            df['STD20'] = df['Close'].rolling(window=window).std()
            df['UpperBand'] = df['MA20'] + (df['STD20'] * std)
            df['LowerBand'] = df['MA20'] - (df['STD20'] * std)

            if actual_date in df.index:
                close_price = float(df.loc[actual_date, 'Close'])
                upper_band = float(df.loc[actual_date, 'UpperBand'])
                lower_band = float(df.loc[actual_date, 'LowerBand'])

                if not pd.isna(upper_band) and band == 'upper' and close_price >= upper_band:
                    result_stocks.append({"ticker": ticker, "high_price": close_price, "upper_band": round(upper_band, 2)})
                elif not pd.isna(lower_band) and band == 'lower' and close_price <= lower_band:
                    result_stocks.append({"ticker": ticker, "low_price": close_price, "lower_band": round(lower_band, 2)})
        
        return result_stocks[:top_n]
    except Exception as e:
        print(f"Error in find_bollinger_band_touch_stocks: {type(e).__name__} - {e}")
        return None

# --- [신규] 기간 내 크로스 발생 횟수 카운트 ---
def count_cross_signal_period(ticker: str, start_date: str, end_date: str, cross_type: str, short_ma: int = 5, long_ma: int = 20) -> dict | None:
    """특정 기간 동안 한 종목의 골든크로스 또는 데드크로스 발생 횟수를 셉니다."""
    try:
        df = get_stock_data(ticker, start_date, end_date)
        if df.empty or len(df) < long_ma + 1:
            return {"ticker": ticker, "count": 0, "reason": "Not enough data"}

        df[f'MA{short_ma}'] = df['Close'].rolling(window=short_ma).mean()
        df[f'MA{long_ma}'] = df['Close'].rolling(window=long_ma).mean()
        
        # 이전 날짜의 MA 값을 현재 행에 추가
        df[f'Prev_MA{short_ma}'] = df[f'MA{short_ma}'].shift(1)
        df[f'Prev_MA{long_ma}'] = df[f'MA{long_ma}'].shift(1)

        analysis_df = df.loc[start_date:end_date].copy()

        count = 0
        dates = []
        if cross_type == 'golden':
            cross_events = analysis_df[(analysis_df[f'MA{short_ma}'] > analysis_df[f'MA{long_ma}']) & (analysis_df[f'Prev_MA{short_ma}'] <= analysis_df[f'Prev_MA{long_ma}'])]
        elif cross_type == 'dead':
            cross_events = analysis_df[(analysis_df[f'MA{short_ma}'] < analysis_df[f'MA{long_ma}']) & (analysis_df[f'Prev_MA{short_ma}'] >= analysis_df[f'Prev_MA{long_ma}'])]
        else:
            return None
        
        count = len(cross_events)
        dates = [d.strftime('%Y-%m-%d') for d in cross_events.index]

        return {"ticker": ticker, "cross_type": cross_type, "count": count, "dates": dates}
    except Exception as e:
        print(f"Error in count_cross_signal_period: {type(e).__name__} - {e}")
        return None

def find_cross_signal_stocks_period(
    start_date: str, 
    end_date: str, 
    cross_type: str, 
    short_ma: int = 5, 
    long_ma: int = 20, 
    top_n: int = 10, 
    market = None
):
    """
    [신규] 특정 기간 동안 골든크로스 또는 데드크로스가 발생한 종목들을 검색합니다.
    """
    try:
        # MA 계산에 필요한 '준비' 기간을 확보하기 위해 실제 데이터 로딩 시작일을 앞당깁니다.
        warm_up_period = pd.Timedelta(days=long_ma + 40)
        actual_start_date = (pd.to_datetime(start_date) - warm_up_period).strftime('%Y-%m-%d')
        
        # 지정된 시장의 모든 종목 데이터를 한 번에 불러옵니다.
        all_data = get_all_tickers_data(actual_start_date, end_date, market)

        if not all_data:
            return []

        result_stocks = []
        
        # 모든 종목에 대해 반복
        for ticker, df in all_data.items():
            if df.empty or len(df) < long_ma + 1:
                continue

            # 이동평균 계산
            df[f'MA{short_ma}'] = df['Close'].rolling(window=short_ma).mean()
            df[f'MA{long_ma}'] = df['Close'].rolling(window=long_ma).mean()
            
            # 이전 날짜의 MA 값을 현재 행에 추가
            df[f'Prev_MA{short_ma}'] = df[f'MA{short_ma}'].shift(1)
            df[f'Prev_MA{long_ma}'] = df[f'MA{long_ma}'].shift(1)

            # 사용자가 요청한 실제 기간 내의 데이터만 필터링
            analysis_df = df.loc[start_date:end_date].copy()
            
            if analysis_df.empty:
                continue

            cross_events = pd.DataFrame() # 빈 데이터프레임으로 초기화
            if cross_type == 'golden':
                cross_events = analysis_df[
                    (analysis_df[f'MA{short_ma}'] > analysis_df[f'MA{long_ma}']) & 
                    (analysis_df[f'Prev_MA{short_ma}'] <= analysis_df[f'Prev_MA{long_ma}'])
                ]
            elif cross_type == 'dead':
                cross_events = analysis_df[
                    (analysis_df[f'MA{short_ma}'] < analysis_df[f'MA{long_ma}']) & 
                    (analysis_df[f'Prev_MA{short_ma}'] >= analysis_df[f'Prev_MA{long_ma}'])
                ]

            # 해당 기간 내에 크로스가 발생했다면 결과에 추가
            if not cross_events.empty:
                # 기간 내 첫 번째 크로스 발생일을 기록
                first_cross_date = cross_events.index[0]
                result_stocks.append({
                    "ticker": ticker,
                    "signal": f"{cross_type}_cross",
                    "date": first_cross_date.strftime('%Y-%m-%d')
                })

        # 크로스가 발생한 날짜 순으로 정렬
        sorted_list = sorted(result_stocks, key=lambda x: x['date'])
        
        return sorted_list[:top_n]

    except Exception as e:
        print(f"Error in find_cross_signal_stocks_period: {type(e).__name__} - {e}")
        import traceback
        traceback.print_exc()
        return None
