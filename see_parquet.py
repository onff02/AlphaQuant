# 282330.KS_master.parquet

import os
import datetime
import pandas as pd
import yfinance as yf
from typing import Union

DATA_CACHE_DIR = "stock_data"
def get_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    효율적인 마스터 캐시를 사용하여 주식 데이터를 가져옵니다.
    """
    master_cache_file = os.path.join(DATA_CACHE_DIR, f"{ticker}_master.parquet")
    print(master_cache_file)
    
    if os.path.exists(master_cache_file):
        df_master = pd.read_parquet(master_cache_file)
        print(df_master)
        if isinstance(df_master.index, pd.DatetimeIndex) and df_master.index.tz is not None:
            df_master.index = df_master.index.tz_localize(None)

        if not df_master.empty:
            print(f"Cache hit for {ticker}.")
            cache_start = df_master.index.min()
            cache_end = df_master.index.max()
            req_start = pd.to_datetime(start_date)
            req_end = pd.to_datetime(end_date)

            print(f"Cache Range: {cache_start} to {cache_end}"
                  f" | Requested Range: {req_start} to {req_end}")

            if cache_start <= req_start and cache_end >= req_end:
                print(df_master.loc[start_date:end_date])
                return df_master.loc[start_date:end_date]
        else:
             return pd.DataFrame()

print(get_stock_data("000300.KS", "2023-01-03", "2023-01-05"))
