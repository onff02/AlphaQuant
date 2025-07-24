import os
import json
import datetime
import pandas as pd
import yfinance as yf
import io
import requests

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
def get_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    주식 데이터를 다운로드하고 시간대 정보와 중복 인덱스를 제거하여 표준화합니다.
    """
    cache_file = os.path.join(DATA_CACHE_DIR, f"{ticker}_{start_date}_{end_date}.parquet")
    if os.path.exists(cache_file):
        df = pd.read_parquet(cache_file)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df
    else:
        print(f"Downloading {ticker} data from yfinance.")
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if df.empty: return pd.DataFrame()
            
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            if not df.index.is_unique:
                print(f"Warning: Duplicate index found for {ticker}. Keeping first entry.")
                df = df[~df.index.duplicated(keep='first')]

            df.to_parquet(cache_file)
            return df
        except Exception as e:
            print(f"Error downloading {ticker}: {e}")
            return pd.DataFrame()

def get_all_tickers_data(start_date: str, end_date: str, market: str | None = None) -> dict[str, pd.DataFrame]:
    all_data = {}
    
    # GENERALIZATION: 시장별 필터링 기능 추가
    target_tickers = list(TICKER_INFO.keys())
    if market:
        market_upper = market.upper()
        target_tickers = [
            ticker for ticker, info in TICKER_INFO.items() 
            if info['market'].upper() == market_upper
        ]

    # 정확도와 속도의 균형을 위해 조회 종목 수 제한
    target_tickers = target_tickers
    print(f"Fetching data for {len(target_tickers)} tickers" + (f" in {market} market." if market else "."))

    for ticker in target_tickers:
        df = get_stock_data(ticker, start_date, end_date)
        if not df.empty:
            all_data[ticker] = df
    return all_data

get_all_tickers_data("2023-01-01", "2025-07-23")  # 예시로 전체 데이터 다운로드