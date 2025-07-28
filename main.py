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

# .env 파일에서 환경 변수 로드 (API 키 관리를 위해)
load_dotenv()

# --- 1. 설정 (Configuration) ---
# 네이버 클라우드 HyperClovaX API 키 및 정보 설정
NCP_CLOVA_API_KEY = "nv-2a1068829344404c819642f6fd066503N1Mj"
# 사용자 제공 코드를 기반으로 API URL 및 모델 ID 수정
HYPERCLOVA_API_BASE_URL = "https://clovastudio.stream.ntruss.com/testapp/v3/chat-completions"
MODEL_ID = "HCX-005" 


# 데이터 캐싱을 위한 디렉토리
DATA_CACHE_DIR = "stock_data"
if not os.path.exists(DATA_CACHE_DIR):
    os.makedirs(DATA_CACHE_DIR)

# --- KRX에서 전체 Ticker 및 종목 정보 로딩 ---
def get_krx_market_data():
    """
    KRX 정보데이터시스템에서 전체 종목 티커, 이름, 시장 정보를 다운로드하고 캐싱합니다.
    """
    ticker_info_cache_file = "ticker_info.json"

    # 캐시 파일이 존재하면 로드
    if os.path.exists(ticker_info_cache_file):
        print("Loading market data from cache.")
        with open(ticker_info_cache_file, 'r', encoding='utf-8') as f:
            ticker_info = json.load(f)
        return ticker_info

    print("Downloading all stock market data from KRX.")
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        otp_url = 'http://data.krx.co.kr/comm/fileDn/GenerateOTP/generate.cmd'
        down_url = 'http://data.krx.co.kr/comm/fileDn/download_csv/download.cmd'

        # KOSPI
        otp_params_kospi = {
            'mktId': 'STK', 'trdDd': datetime.date.today().strftime('%Y%m%d'), 'money': '1',
            'csvxls_isNo': 'false', 'name': 'fileDown', 'url': 'dbms/MDC/STAT/standard/MDCSTAT01501'
        }
        otp = requests.get(otp_url, params=otp_params_kospi, headers=headers).text
        response_kospi = requests.post(down_url, data={'code': otp}, headers=headers)
        response_kospi.encoding = 'euc-kr'
        df_kospi = pd.read_csv(io.StringIO(response_kospi.text))

        # KOSDAQ
        otp_params_kosdaq = otp_params_kospi.copy()
        otp_params_kosdaq['mktId'] = 'KSQ'
        otp = requests.get(otp_url, params=otp_params_kosdaq, headers=headers).text
        response_kosdaq = requests.post(down_url, data={'code': otp}, headers=headers)
        response_kosdaq.encoding = 'euc-kr'
        df_kosdaq = pd.read_csv(io.StringIO(response_kosdaq.text))

        df_kospi['market'] = 'KOSPI'
        df_kosdaq['market'] = 'KOSDAQ'
        df_market = pd.concat([df_kospi, df_kosdaq]).reset_index(drop=True)
        
        df_market['yfinance_ticker'] = df_market.apply(
            lambda row: f"{str(row['종목코드']).zfill(6)}.{'KS' if row['market'] == 'KOSPI' else 'KQ'}",
            axis=1
        )
        
        ticker_info = {
            row['yfinance_ticker']: {
                'company_name': row['종목명'],
                'market': row['market']
            } for _, row in df_market.iterrows()
        }

        with open(ticker_info_cache_file, 'w', encoding='utf-8') as f:
            json.dump(ticker_info, f, ensure_ascii=False, indent=2)

        print(f"Saved {len(ticker_info)} tickers.")
        return ticker_info

    except Exception as e:
        print(f"Error downloading tickers from KRX: {e}")
        print("Falling back to the default ticker list.")
        return {
            "005930.KS": {"company_name": "삼성전자", "market": "KOSPI"},
            "000660.KS": {"company_name": "SK하이닉스", "market": "KOSPI"},
            "175160.KQ": {"company_name": "씨유메디칼", "market": "KOSDAQ"},
        }

TICKER_INFO = get_krx_market_data()
COMPANY_NAME_TO_TICKER = {info['company_name']: ticker for ticker, info in TICKER_INFO.items()}


# --- 2. 데이터 핸들러 (Data Handler) ---
def get_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    효율적인 마스터 캐시를 사용하여 주식 데이터를 가져옵니다.
    """
    master_cache_file = os.path.join(DATA_CACHE_DIR, f"{ticker}_master.parquet")
    
    if os.path.exists(master_cache_file):
        df_master = pd.read_parquet(master_cache_file)
        if isinstance(df_master.index, pd.DatetimeIndex) and df_master.index.tz is not None:
            df_master.index = df_master.index.tz_localize(None)
        
        if not df_master.empty:
            cache_start = df_master.index.min()
            cache_end = df_master.index.max()
            req_start = pd.to_datetime(start_date)
            req_end = pd.to_datetime(end_date)

            if cache_start <= req_start and cache_end >= req_end:
                return df_master.loc[start_date:end_date]
        else:
             return pd.DataFrame()

    print(f"Cache miss for {ticker}. Downloading full data range.")
    try:
        # 데이터 부족 방지를 위해 항상 충분한 기간 다운로드
        full_start_date = "2023-01-01"
        full_end_date = (datetime.date.today() + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
        df_full = yf.download(ticker, start=full_start_date, end=full_end_date, progress=False)
        
        if df_full.empty or len(df_full.columns) == 0:
            pd.DataFrame().to_parquet(master_cache_file)
            return pd.DataFrame()
        
        if df_full.index.tz is not None:
            df_full.index = df_full.index.tz_localize(None)

        if not df_full.index.is_unique:
            df_full = df_full[~df_full.index.duplicated(keep='first')]

        df_full.to_parquet(master_cache_file)
        
        return df_full.loc[start_date:end_date]
    except Exception as e:
        print(f"Error downloading {ticker}: {e}")
        return pd.DataFrame()

def get_all_tickers_data(start_date: str, end_date: str, market: str | None = None) -> dict[str, pd.DataFrame]:
    all_data = {}
    
    target_tickers = list(TICKER_INFO.keys())
    if market:
        market_upper = market.upper()
        target_tickers = [
            ticker for ticker, info in TICKER_INFO.items() 
            if info['market'].upper() == market_upper
        ]
    
    print(f"Fetching data for {len(target_tickers)} tickers" + (f" in {market} market." if market else "."))

    for ticker in target_tickers:
        df = get_stock_data(ticker, start_date, end_date)
        if not df.empty:
            all_data[ticker] = df
    return all_data


# --- 3. 금융 분석 도구 (Financial Analysis Tools) ---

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
    # ... (기존 코드와 동일)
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

def find_price_change_stocks(date: str, top_n: int = 5, change_type: str = 'increase', percentage_threshold: float = 0.0, market: str | None = None) -> list[dict] | None:
    # ... (기존 코드와 동일)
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

def find_rsi_stocks(date: str, top_n: int = 5, rsi_threshold: int = 70, condition: str = 'over', market: str | None = None) -> list[dict] | None:
    # ... (기존 코드와 동일)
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

def find_volume_surge_stocks(date: str, top_n: int = 5, period: int = 20, surge_rate: int = 500, market: str | None = None) -> list[dict] | None:
    # ... (기존 코드와 동일)
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=period + 10)).strftime('%Y-%m-%d')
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
                
                if not pd.isna(volume_ma) and volume_ma > 0:
                    current_surge_rate = (volume / volume_ma) * 100
                    if current_surge_rate >= surge_rate:
                        surge_stocks.append({"ticker": ticker, "surge_rate": round(current_surge_rate, 2), "volume": int(volume)})

        sorted_list = sorted(surge_stocks, key=lambda x: x['surge_rate'], reverse=True)
        return sorted_list[:top_n]
    except Exception as e:
        print(f"Error in find_volume_surge_stocks: {type(e).__name__} - {e}")
        return None

def find_ma_crossover_stocks(date: str, top_n: int = 5, ma_period: int = 50, percentage_threshold: float = 0.0, market: str | None = None) -> list[dict] | None:
    # ... (기존 코드와 동일)
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=ma_period + 10)).strftime('%Y-%m-%d')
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
def find_stocks_above_ma(date: str, ma_period: int, top_n: int = 10, percentage_above: float = 0.0, market: str | None = None) -> list[dict] | None:
    """[개선됨] 종가가 특정 이동평균선보다 특정 % 이상 위에 있는 종목을 찾습니다."""
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=ma_period + 10)).strftime('%Y-%m-%d')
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

def find_ma_cross_signal(date: str, short_ma: int, long_ma: int, cross_type: str, top_n: int = 5, market: str | None = None) -> list[dict] | None:
    # ... (기존 코드와 동일)
    try:
        # 충분한 데이터 확보 (장기 이평선 기준)
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=long_ma + 10)).strftime('%Y-%m-%d')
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
def find_bollinger_band_touch_stocks(date: str, top_n: int = 10, band: str = 'upper', window: int = 20, std: int = 2, market: str | None = None) -> list[dict] | None:
    """볼린저 밴드 상단 또는 하단에 '고가' 또는 '저가'가 터치한 종목을 찾습니다."""
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=window + 10)).strftime('%Y-%m-%d')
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
                high_price = float(df.loc[actual_date, 'High'])
                low_price = float(df.loc[actual_date, 'Low'])
                upper_band = float(df.loc[actual_date, 'UpperBand'])
                lower_band = float(df.loc[actual_date, 'LowerBand'])

                if not pd.isna(upper_band) and band == 'upper' and high_price >= upper_band:
                    result_stocks.append({"ticker": ticker, "high_price": high_price, "upper_band": round(upper_band, 2)})
                elif not pd.isna(lower_band) and band == 'lower' and low_price <= lower_band:
                    result_stocks.append({"ticker": ticker, "low_price": low_price, "lower_band": round(lower_band, 2)})
        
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

        count = 0
        dates = []
        if cross_type == 'golden':
            cross_events = df[(df[f'MA{short_ma}'] > df[f'MA{long_ma}']) & (df[f'Prev_MA{short_ma}'] <= df[f'Prev_MA{long_ma}'])]
        elif cross_type == 'dead':
            cross_events = df[(df[f'MA{short_ma}'] < df[f'MA{long_ma}']) & (df[f'Prev_MA{short_ma}'] >= df[f'Prev_MA{long_ma}'])]
        else:
            return None
        
        count = len(cross_events)
        dates = [d.strftime('%Y-%m-%d') for d in cross_events.index]

        return {"ticker": ticker, "cross_type": cross_type, "count": count, "dates": dates}
    except Exception as e:
        print(f"Error in count_cross_signal_period: {type(e).__name__} - {e}")
        return None


# --- 4. LLM 핸들러 (LLM Handler) ---
def call_hyperclova(messages: list[dict]) -> str:
    # ... (기존 코드와 동일)
    headers = {
        'Authorization': f'Bearer {NCP_CLOVA_API_KEY}',
        'Content-Type': 'application/json; charset=utf-8',
    }
    
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "maxTokens": 1024,
        "temperature": 0.1,
        "topP": 0.8,
        "includeAiFilters": False,
        "requestId": str(uuid.uuid4())
    }
    
    api_url = f"{HYPERCLOVA_API_BASE_URL}/{MODEL_ID}"

    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=90)
        response.raise_for_status()
        return response.json()["result"]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        print(f"HyperClova API Error: {e}")
        if e.response is not None:
            print(f"Response body: {e.response.text}")
        raise HTTPException(status_code=503, detail="LLM 서비스 호출에 실패했습니다.")


def analyze_intent_with_llm(user_query: str) -> dict:
    """[업데이트됨] LLM을 사용하여 사용자의 의도와 파라미터를 분석"""
    
    system_prompt = f"""
    당신은 사용자의 한국어 질문을 기계가 실행할 수 있는 구조화된 JSON 형식으로 변환하는 금융 분석 전문가입니다.
    당신의 출력은 반드시 단일 JSON 객체여야 하며, 다른 어떤 설명도 추가해서는 안 됩니다.

    ## 당신의 임무
    1. 사용자의 질문을 분석하여 `intent`(의도)를 결정하세요.
    2. 해당 의도에 필요한 모든 `params`(파라미터)를 추출하세요.

    ## 오늘 날짜: {datetime.date.today().strftime('%Y-%m-%d')}

    ## 의도 및 파라미터 (Intent and Parameters)

    - `get_price`: 특정 날짜의 주식 종가를 조회합니다.
        - `company_name` (문자열, 필수), `date` (문자열, YYYY-MM-DD, 필수)
    - `find_price_change`: 가격 등락률이 높은 종목을 찾습니다.
        - `date` (문자열, 필수), `change_type` (문자열, 필수, "increase"|"decrease"), `number_1` (정수, 선택, 종목수), `number_2` (실수, 선택, 최소등락률%), `market` (문자열, 선택)
    - `find_ma_crossover`: 이동평균선(MA)을 **상향 돌파**한 종목을 찾습니다.
        - `date` (문자열, 필수), `number_1` (정수, 필수, MA기간), `number_2` (실수, 선택, 최소돌파율%), `number_3` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `find_rsi_stocks`: RSI가 특정 기준을 충족하는 종목을 찾습니다.
        - `date` (문자열, 필수), `condition` (문자열, 필수, "over"|"under"), `number_1` (정수, 필수, RSI값), `number_2` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `find_volume_surge`: 평균 거래량 대비 거래량이 급증한 종목을 찾습니다.
        - `date` (문자열, 필수), `number_1` (정수, 필수, 평균기간), `number_2` (정수, 필수, 급증비율%), `number_3` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `find_stocks_above_ma`: 종가가 특정 이동평균선 **위에 있거나 특정 % 이상 높은** 종목을 찾습니다.
        - `date` (문자열, 필수), `number_1` (정수, 필수, MA기간), `number_2` (정수, 선택, 종목수), `number_3` (실수, 선택, 최소이격도%), `market` (문자열, 선택)
    - `find_ma_cross_signal`: 특정일에 골든크로스 또는 데드크로스 발생 종목을 찾습니다.
        - `date` (문자열, 필수), `cross_type` (문자열, 필수, "golden"|"dead"), `number_1` (정수, 필수, 단기MA), `number_2` (정수, 필수, 장기MA), `number_3` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `find_bollinger_band_touch`: 볼린저 밴드 상단/하단에 터치한 종목을 찾습니다.
        - `date` (문자열, 필수), `band` (문자열, 필수, "upper"|"lower"), `number_1` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `count_cross_signal_period`: 특정 기간 동안 한 종목의 크로스 발생 횟수를 셉니다.
        - `company_name` (문자열, 필수), `start_date` (문자열, 필수), `end_date` (문자열, 필수), `cross_type` (문자열, 필수, "golden"|"dead"), `number_1` (정수, 선택, 단기MA), `number_2` (정수, 선택, 장기MA)
    - `ambiguous_query`: 질문이 모호할 경우.
        - `reason` (문자열, 필수)
    - `unknown`: 의도를 파악할 수 없는 경우.

    ## 예시
    - 질문: "2024-10-02에 종가가 5일 이동평균보다 10% 이상 높은 종목을 알려줘"
      ```json
      {{ "intent": "find_stocks_above_ma", "params": {{ "date": "2024-10-02", "number_1": 5, "number_3": 10.0 }} }}
      ```
    - 질문: "2025-06-24에 볼린저 밴드 상단에 터치한 종목을 알려줘"
      ```json
      {{ "intent": "find_bollinger_band_touch", "params": {{ "date": "2025-06-24", "band": "upper" }} }}
      ```
    - 질문: "씨유메디칼에서 2024-06-01부터 2025-06-30까지 데드크로스가 몇번 발생했어?"
      ```json
      {{ "intent": "count_cross_signal_period", "params": {{ "company_name": "씨유메디칼", "start_date": "2024-06-01", "end_date": "2025-06-30", "cross_type": "dead" }} }}
      ```
    - 질문: "2024-09-12에 거래량이 20일 평균 대비 500% 이상 급증한 종목을 알려줘"
      ```json
      {{ "intent": "find_volume_surge", "params": {{ "date": "2024-09-12", "number_1": 20, "number_2": 500 }} }}
      ```
    """
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"질문: {user_query}"}
    ]
    
    try:
        llm_response = call_hyperclova(messages)
        json_match = re.search(r'\{.*\}', llm_response, re.DOTALL)
        if not json_match:
            raise ValueError("LLM response does not contain a valid JSON object.")
        
        intent_data = json.loads(json_match.group())
        return intent_data
    except (json.JSONDecodeError, ValueError) as e:
        print(f"LLM response parsing error: {e}\nResponse content: {llm_response}")
        return {"intent": "unknown", "params": {}}
    except HTTPException as e:
        raise e


def generate_final_answer_with_llm(user_query: str, tool_result: any, intent_data: dict) -> str:
    # ... (기존 코드와 동일)
    if tool_result is None or (isinstance(tool_result, list) and not tool_result):
        return "요청하신 조건에 맞는 종목을 찾지 못했거나 데이터를 가져오는 데 실패했습니다."

    ticker_company_map = {ticker: info['company_name'] for ticker, info in TICKER_INFO.items()}
    
    processed_result = tool_result
    if isinstance(tool_result, list):
        processed_result = [
            {**item, 'company_name': ticker_company_map.get(item.get('ticker'), item.get('ticker'))}
            for item in tool_result
        ]
    elif isinstance(tool_result, dict) and 'ticker' in tool_result:
        tool_result['company_name'] = ticker_company_map.get(tool_result['ticker'], tool_result['ticker'])
        processed_result = tool_result


    system_prompt = """
    당신은 친절하고 유용한 금융 AI 비서입니다. 당신의 목표는 제공된 데이터에만 근거하여 정확하고 이해하기 쉬운 답변을 한국어로 제공하는 것입니다.

    다음 단계를 따르세요:
    1.  **분석**: 사용자의 원본 질문과 시스템이 찾은 데이터를 살펴보세요.
    2.  **생각**: 데이터가 질문에 어떻게 답하는지 한 문장으로 간략하게 설명하세요. 이것은 당신의 내부적인 사고 과정입니다.
    3.  **답변**: 사용자를 위해 최종적이고, 정중하며, 명확한 답변을 한국어로 작성하세요. 최종 답변에 당신의 사고 과정을 포함하지 마세요. 특히 `ticker` 같은 내부 식별자는 답변에 노출하지 말고 `company_name`을 사용하세요. 숫자 데이터는 적절히 포맷팅해주세요 (예: 12345.67 -> 12,345.67).

    당신의 출력은 "thought"와 "final_answer"라는 두 개의 키를 가진 JSON 객체여야 합니다.
    """
    
    user_prompt = f"""
    ## 사용자의 원본 질문
    "{user_query}"

    ## 시스템이 찾은 데이터
    ```json
    {json.dumps(processed_result, ensure_ascii=False, indent=2)}
    ```

    이제 "thought"와 "final_answer"를 포함한 JSON을 생성해주세요.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        llm_response = call_hyperclova(messages)
        try:
            json_match = re.search(r'\{.*\}', llm_response, re.DOTALL)
            if not json_match:
                print("LLM did not return a JSON object. Using the full response as the answer.")
                return llm_response

            response_data = json.loads(json_match.group())
            print(f"LLM Thought: {response_data.get('thought')}")
            final_answer = response_data.get("final_answer")

            if not final_answer:
                 print("JSON is valid but 'final_answer' key is missing. Using the full response.")
                 return llm_response
            
            return final_answer
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Could not parse LLM response as JSON ({e}). Treating the entire response as the final answer.")
            return llm_response

    except HTTPException:
        return "답변을 생성하는 데 실패했습니다. 잠시 후 다시 시도해주세요."


# --- 5. API 서버 (FastAPI Application) ---
app = FastAPI()

@app.get("/agent")
async def handle_agent_query(request: Request):
    """[업데이트됨] 대회 평가를 위한 메인 API 엔드포인트."""
    user_query = request.query_params.get('question')
    if not user_query:
        raise HTTPException(status_code=400, detail="'question' 파라미터가 필요합니다.")

    try:
        # 1. 의도 분석
        intent_data = analyze_intent_with_llm(user_query)
        intent = intent_data.get("intent")
        params = intent_data.get("params", {})
        print(f"Intent Analysis Result: {intent_data}")

        # 2. 도구 실행
        tool_result = None
        if intent == "get_price":
            company_name = params.get("company_name")
            if company_name and company_name in COMPANY_NAME_TO_TICKER:
                params['ticker'] = COMPANY_NAME_TO_TICKER[company_name]
                tool_result = get_price_on_date(params['ticker'], params['date'])
            else:
                return JSONResponse(content={'answer': f"'{company_name}'에 해당하는 종목을 찾을 수 없습니다."})

        elif intent == "find_price_change":
            tool_result = find_price_change_stocks(
                date=params['date'],
                top_n=int(params.get('number_1', 5)),
                change_type=params.get('change_type', 'increase'),
                percentage_threshold=float(params.get('number_2', 0.0)),
                market=params.get('market')
            )
        
        elif intent == "find_ma_crossover":
            tool_result = find_ma_crossover_stocks(
                date=params['date'],
                ma_period=int(params.get('number_1', 50)),
                percentage_threshold=float(params.get('number_2', 0.0)),
                top_n=int(params.get('number_3', 5)),
                market=params.get('market')
            )

        elif intent == "find_rsi_stocks":
            tool_result = find_rsi_stocks(
                date=params['date'],
                rsi_threshold=int(params.get('number_1', 70)),
                condition=params.get('condition', 'over'),
                top_n=int(params.get('number_2', 5)),
                market=params.get('market')
            )

        elif intent == "find_volume_surge":
            tool_result = find_volume_surge_stocks(
                date=params['date'],
                period=int(params.get('number_1', 20)),
                surge_rate=int(params.get('number_2', 500)),
                top_n=int(params.get('number_3', 5)),
                market=params.get('market')
            )
        
        elif intent == "find_stocks_above_ma":
            tool_result = find_stocks_above_ma(
                date=params['date'],
                ma_period=int(params['number_1']),
                top_n=int(params.get('number_2', 10)),
                percentage_above=float(params.get('number_3', 0.0)), # 개선된 파라미터
                market=params.get('market')
            )
        
        elif intent == "find_ma_cross_signal":
            tool_result = find_ma_cross_signal(
                date=params['date'],
                short_ma=int(params['number_1']),
                long_ma=int(params['number_2']),
                cross_type=params['cross_type'],
                top_n=int(params.get('number_3', 5)),
                market=params.get('market')
            )
        
        # --- 신규 도구 실행 로직 추가 ---
        elif intent == "find_bollinger_band_touch":
            tool_result = find_bollinger_band_touch_stocks(
                date=params['date'],
                band=params.get('band', 'upper'),
                top_n=int(params.get('number_1', 10)),
                market=params.get('market')
            )
            
        elif intent == "count_cross_signal_period":
            company_name = params.get("company_name")
            if company_name and company_name in COMPANY_NAME_TO_TICKER:
                ticker = COMPANY_NAME_TO_TICKER[company_name]
                tool_result = count_cross_signal_period(
                    ticker=ticker,
                    start_date=params['start_date'],
                    end_date=params['end_date'],
                    cross_type=params['cross_type'],
                    short_ma=int(params.get('number_1', 5)),
                    long_ma=int(params.get('number_2', 20))
                )
            else:
                 return JSONResponse(content={'answer': f"'{company_name}'에 해당하는 종목을 찾을 수 없습니다."})
        # --- -------------------- ---

        elif intent == "ambiguous_query":
            reason = params.get('reason', "질문이 모호합니다.")
            final_answer = f"질문을 더 명확하게 해주시겠어요? ({reason})"
            return JSONResponse(content={'answer': final_answer})

        else: # unknown
            final_answer = "죄송합니다. 질문의 의도를 파악하지 못했습니다. 더 명확하게 질문해주시겠어요?"
            return JSONResponse(content={'answer': final_answer})

        print(f"Tool Execution Result: {tool_result}")

        # 3. 답변 생성
        final_answer = generate_final_answer_with_llm(user_query, tool_result, intent_data)
        return JSONResponse(content={'answer': final_answer})

    except HTTPException as e:
        raise e
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Internal Server Error: {e}")
        raise HTTPException(status_code=500, detail=f"서버 내부 오류 발생: {e}")


# --- 서버 실행 ---
if __name__ == "__main__":
    print("FastAPI 서버를 시작합니다. http://127.0.0.1:8000/docs 에서 API 문서를 확인하세요.")
    if NCP_CLOVA_API_KEY == "YOUR_API_KEY_HERE":
        print("\n[경고] HyperClovaX API 키가 설정되지 않았습니다. `NCP_CLOVA_API_KEY` 환경 변수를 설정하거나 코드 내에서 직접 수정해주세요.\n")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)