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


# 데이터 캐싱을 위한 디렉토리
DATA_CACHE_DIR = "stock_data"
if not os.path.exists(DATA_CACHE_DIR):
    os.makedirs(DATA_CACHE_DIR)

# --- KRX에서 전체 Ticker 및 종목 정보 로딩 ---
def get_krx_market_data(force_download: bool = False):
    """
    KRX 정보데이터시스템에서 전체 종목 티커, 이름, 시장 정보를 다운로드하고 캐싱합니다.
    """
    ticker_info_cache_file = "ticker_info.json"

    # 캐시 파일이 존재하면 로드
    if os.path.exists(ticker_info_cache_file) and not force_download:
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

def download_full_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    master_cache_file = os.path.join(DATA_CACHE_DIR, f"{ticker}_master.parquet")
    try:
        # 데이터 부족 방지를 위해 항상 충분한 기간 다운로드
        full_start_date = "2022-12-01"
        full_end_date = (datetime.date.today() + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
        df_full = yf.download(ticker, start=full_start_date, end=full_end_date, progress=False)
        print(df_full.head())
        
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
            return df_master.loc[start_date:end_date]
        else:
             return pd.DataFrame()
    else:
        print(f"Cache miss for {ticker}. Downloading full data range.")
        return download_full_data(ticker, start_date, end_date)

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

if __name__ == "__main__":
    TICKER_INFO = get_krx_market_data(force_download=True)
    COMPANY_NAME_TO_TICKER = {info['company_name']: ticker for ticker, info in TICKER_INFO.items()}
    target_tickers = list(TICKER_INFO.keys())
    print(f"Fetching data for {len(target_tickers)} tickers")

    for ticker in target_tickers:
        download_full_data(ticker, "2022-12-01", "2026-01-02")
