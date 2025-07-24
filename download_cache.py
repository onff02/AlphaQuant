import os
import json
import datetime
import pandas as pd
import yfinance as yf
import io
import requests
import time
import concurrent.futures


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
        
        # GENERALIZATION: Ticker 정보를 더 구조적으로 관리
        ticker_info = {
            row['yfinance_ticker']: {
                'company_name': row['종목명'],
                'market': row['market']
            } for _, row in df_market.iterrows()
        }

        # 캐시 파일 저장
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
            "035420.KS": {"company_name": "NAVER", "market": "KOSPI"},
            "035720.KS": {"company_name": "카카오", "market": "KOSPI"},
            "005380.KS": {"company_name": "현대차", "market": "KOSPI"},
            "051910.KS": {"company_name": "LG화학", "market": "KOSPI"}
        }

TICKER_INFO = get_krx_market_data()
COMPANY_NAME_TO_TICKER = {info['company_name']: ticker for ticker, info in TICKER_INFO.items()}


# --- 2. 데이터 핸들러 (Data Handler) ---
# --- 캐시 효율 개선 ---
def get_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    효율적인 마스터 캐시를 사용하여 주식 데이터를 가져옵니다.
    요청된 범위가 캐시에 있으면 바로 반환하고, 없으면 전체 데이터를 다운로드하여 캐시를 생성합니다.
    """
    master_cache_file = os.path.join(DATA_CACHE_DIR, f"{ticker}_master.parquet")
    
    # 마스터 캐시 파일이 있는지 확인
    if os.path.exists(master_cache_file):
        df_master = pd.read_parquet(master_cache_file)
        if df_master.index.tz is not None:
            df_master.index = df_master.index.tz_localize(None)
        
        # 요청된 데이터가 캐시 범위 내에 있는지 확인
        # 캐시가 비어있지 않은 경우에만 날짜 비교
        if not df_master.empty:
            cache_start = df_master.index.min()
            cache_end = df_master.index.max()
            req_start = pd.to_datetime(start_date)
            req_end = pd.to_datetime(end_date)

            if cache_start <= req_start and cache_end >= req_end:
                print(f"Cache hit for {ticker}. Loading from master cache.")
                return df_master.loc[start_date:end_date]
        else: # 캐시 파일은 있지만 비어있는 경우 (이전에 다운로드 실패한 종목)
             return pd.DataFrame()


    # 캐시가 없거나 범위를 벗어나면 전체 데이터 다운로드
    print(f"Cache miss for {ticker}. Downloading full data range to create master cache.")
    try:
        # 대회 요구사항에 맞춰 2023년부터 현재까지 다운로드
        full_start_date = "2023-01-01"
        full_end_date = datetime.date.today().strftime('%Y-%m-%d')
        df_full = yf.download(ticker, start=full_start_date, end=full_end_date, progress=False)
        
        if df_full.empty or len(df_full.columns) == 0:
            print(f"Warning: No data for {ticker}. Creating empty cache.")
            pd.DataFrame().to_parquet(master_cache_file) # 빈 파일도 캐싱하여 반복 다운로드 방지
            return pd.DataFrame()
        
        if df_full.index.tz is not None:
            df_full.index = df_full.index.tz_localize(None)

        if not df_full.index.is_unique:
            df_full = df_full[~df_full.index.duplicated(keep='first')]

        # 마스터 캐시 파일 저장
        df_full.to_parquet(master_cache_file)
        
        # 요청된 범위의 데이터 반환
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

    target_tickers = target_tickers[:100]
    print(f"Fetching data for {len(target_tickers)} tickers" + (f" in {market} market." if market else "."))

    for ticker in target_tickers:
        df = get_stock_data(ticker, start_date, end_date)
        if not df.empty:
            all_data[ticker] = df
    return all_data


get_all_tickers_data("2023-01-01", "2025-07-23")
