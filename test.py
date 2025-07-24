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
MODEL_ID = "HCX-005" # 사용자가 수정한 모델 ID 유지


# 데이터 캐싱을 위한 디렉토리
DATA_CACHE_DIR = "stock_data"
if not os.path.exists(DATA_CACHE_DIR):
    os.makedirs(DATA_CACHE_DIR)

# --- KRX에서 전체 Ticker 및 종목 정보 로딩 ---
def get_krx_market_data():
    """
    KRX 정보데이터시스템에서 전체 종목 티커와 '회사명-티커' 맵을 다운로드하고 캐싱합니다.
    """
    ticker_cache_file = "tickers.json"
    map_cache_file = "company_ticker_map.json"

    # 캐시 파일이 존재하면 로드
    if os.path.exists(ticker_cache_file) and os.path.exists(map_cache_file):
        print("Loading market data from cache.")
        with open(ticker_cache_file, 'r', encoding='utf-8') as f:
            tickers = json.load(f)
        with open(map_cache_file, 'r', encoding='utf-8') as f:
            company_map = json.load(f)
        return tickers, company_map

    print("Downloading all stock market data from KRX.")
    try:
        # KOSPI 종목 다운로드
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

        # 데이터 가공
        df_kospi['market'] = 'KOSPI'
        df_kosdaq['market'] = 'KOSDAQ'
        df_market = pd.concat([df_kospi, df_kosdaq]).reset_index(drop=True)
        
        # yfinance에서 사용할 Ticker 형식으로 변환
        df_market['yfinance_ticker'] = df_market.apply(
            lambda row: f"{str(row['종목코드']).zfill(6)}.{'KS' if row['market'] == 'KOSPI' else 'KQ'}",
            axis=1
        )
        
        all_tickers = df_market['yfinance_ticker'].tolist()
        # 회사명을 Key, Ticker를 Value로 하는 딕셔너리 생성
        company_map = pd.Series(df_market.yfinance_ticker.values, index=df_market.종목명).to_dict()

        # 캐시 파일 저장
        with open(ticker_cache_file, 'w', encoding='utf-8') as f:
            json.dump(all_tickers, f)
        with open(map_cache_file, 'w', encoding='utf-8') as f:
            json.dump(company_map, f, ensure_ascii=False, indent=2)

        print(f"Saved {len(all_tickers)} tickers and {len(company_map)} companies.")
        return all_tickers, company_map

    except Exception as e:
        print(f"Error downloading tickers from KRX: {e}")
        print("Falling back to the default ticker list.")
        default_tickers = ["005930.KS", "000660.KS", "035420.KS", "035720.KS", "005380.KS", "051910.KS"]
        default_map = {"삼성전자": "005930.KS", "SK하이닉스": "000660.KS", "NAVER": "035420.KS", "카카오": "035720.KS", "현대차": "005380.KS", "LG화학": "051910.KS"}
        return default_tickers, default_map

TICKERS, COMPANY_TICKER_MAP = get_krx_market_data()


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
            
            # 시간대 정보 제거
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            # 중복 인덱스 제거 (안정성 강화)
            if not df.index.is_unique:
                print(f"Warning: Duplicate index found for {ticker}. Keeping first entry.")
                df = df[~df.index.duplicated(keep='first')]

            df.to_parquet(cache_file)
            return df
        except Exception as e:
            print(f"Error downloading {ticker}: {e}")
            return pd.DataFrame()

def get_all_tickers_data(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    all_data = {}
    print(f"Fetching data for {len(TICKERS)} tickers...")
    # For demonstration, limit the number of tickers
    for ticker in TICKERS[:100]: # 모든 티커를 대상으로 하면 시간이 매우 오래 걸리므로 100개로 제한
        df = get_stock_data(ticker, start_date, end_date)
        if not df.empty:
            all_data[ticker] = df
    return all_data


# --- 3. 금융 분석 도구 (Financial Analysis Tools) ---

def _find_actual_trading_day(date_str: str, all_data: dict[str, pd.DataFrame]) -> pd.Timestamp | None:
    """입력된 날짜와 가장 가까운 이전 거래일을 찾습니다."""
    if not all_data:
        return None
    
    trading_days_set = set()
    for df in all_data.values():
        trading_days_set.update(df.index)
    
    if not trading_days_set:
        return None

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
        
        # --- 오류 수정: .loc 및 float() 캐스팅으로 스칼라 값 보장 ---
        price = float(df.loc[actual_date, 'Close'])
        return {"ticker": ticker, "date": actual_date.strftime('%Y-%m-%d'), "close_price": price}
    except Exception as e:
        print(f"Error in get_price_on_date: {type(e).__name__} - {e}")
    return None

def get_top_volume_stocks(date: str, top_n: int = 10) -> list[dict] | None:
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=7)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date)
        
        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        volume_list = []
        for ticker, df in all_data.items():
            if actual_date in df.index:
                # --- 오류 수정: .loc 및 float() 캐스팅으로 스칼라 값 보장 ---
                volume = float(df.loc[actual_date, 'Volume'])
                volume_list.append({"ticker": ticker, "volume": volume})
        
        sorted_list = sorted(volume_list, key=lambda x: x['volume'], reverse=True)
        return sorted_list[:top_n]
    except Exception as e:
        print(f"Error in get_top_volume_stocks: {type(e).__name__} - {e}")
        return None

def find_volume_increase_stocks(date: str, percentage_increase: float) -> list[dict] | None:
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=10)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date)
        
        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        result_stocks = []
        for ticker, df in all_data.items():
            if len(df) < 2: continue
            
            if actual_date not in df.index: continue
            date_loc = df.index.get_loc(actual_date)

            if date_loc > 0:
                prev_date = df.index[date_loc - 1]
                
                # --- 오류 수정: .loc 및 float() 캐스팅으로 스칼라 값 보장 ---
                today_volume = float(df.loc[actual_date, 'Volume'])
                prev_volume = float(df.loc[prev_date, 'Volume'])

                if prev_volume > 0:
                    increase_ratio = (today_volume / prev_volume) - 1
                    if increase_ratio * 100 >= percentage_increase:
                        result_stocks.append({"ticker": ticker, "increase_percentage": round(increase_ratio * 100, 2)})
        return result_stocks
    except Exception as e:
        print(f"Error in find_volume_increase_stocks: {type(e).__name__} - {e}")
    return None

def find_ma_crossover_stocks(date: str, ma_period: int = 50, percentage_threshold: float = 10.0) -> list[dict] | None:
    try:
        start_date = (pd.to_datetime(date) - pd.Timedelta(days=ma_period + 10)).strftime('%Y-%m-%d')
        end_date = (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        all_data = get_all_tickers_data(start_date, end_date)

        actual_date = _find_actual_trading_day(date, all_data)
        if actual_date is None: return []

        result_stocks = []
        for ticker, df in all_data.items():
            if len(df) < ma_period: continue
            df[f'MA{ma_period}'] = df['Close'].rolling(window=ma_period).mean()
            
            if actual_date in df.index:
                # --- 오류 수정: .loc 및 float() 캐스팅으로 스칼라 값 보장 ---
                ma_price = float(df.loc[actual_date, f'MA{ma_period}'])

                if not pd.isna(ma_price):
                    date_loc = df.index.get_loc(actual_date)
                    if date_loc > 0:
                        prev_date = df.index[date_loc - 1]
                        
                        close_price = float(df.loc[actual_date, 'Close'])
                        prev_close_price = float(df.loc[prev_date, 'Close'])
                        prev_ma_price = float(df.loc[prev_date, f'MA{ma_period}'])

                        if close_price > ma_price * (1 + percentage_threshold / 100):
                            if prev_close_price <= prev_ma_price:
                                 result_stocks.append({
                                     "ticker": ticker, 
                                     "close_price": close_price, 
                                     f"ma{ma_period}_price": round(ma_price, 2)
                                })
        return result_stocks
    except Exception as e:
        print(f"Error in find_ma_crossover_stocks: {type(e).__name__} - {e}")
    return None


# --- 4. LLM 핸들러 (LLM Handler) ---
def call_hyperclova(messages: list[dict]) -> str:
    """HyperClovaX Chat Completion API를 호출하는 함수 (사용자 제공 코드로 수정)"""
    headers = {
        'Authorization': f'Bearer {NCP_CLOVA_API_KEY}',
        'Content-Type': 'application/json; charset=utf-8',
    }
    
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "maxTokens": 1024,
        "temperature": 0.2,
        "topP": 0.85,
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
    """LLM을 사용하여 사용자의 의도와 파라미터를 분석"""
    
    system_prompt = f"""
    당신은 사용자의 한국어 질문을 분석하여 금융 작업을 수행하기 위한 JSON 형식으로 변환하는 금융 전문가입니다.
    출력은 반드시 JSON 객체 형식이어야 합니다. 다른 설명은 절대 추가하지 마세요.

    1. 사용자의 의도(intent)를 다음 중 하나로 분류하세요:
    - "get_price": 특정 날짜의 주식 종가 조회
    - "get_top_volume": 특정 날짜의 거래량 상위 종목 조회
    - "find_volume_increase": 전일 대비 거래량 급증 종목 검색
    - "find_ma_crossover": 이동평균선 상향 돌파 종목 검색
    - "ambiguous_query": '최근', '많이' 등 기준이 모호하여 명확화가 필요한 경우
    - "unknown": 위 의도에 해당하지 않는 경우

    2. 질문에서 다음 파라미터(parameter)를 추출하세요:
    - "company_name": 회사 이름 (예: "삼성전자")
    - "date": 'YYYY-MM-DD' 형식의 날짜. "오늘"은 {datetime.date.today().strftime('%Y-%m-%d')}, "어제"는 {(datetime.date.today() - datetime.timedelta(days=1)).strftime('%Y-%m-%d')}로 변환하세요.
    - "number_1": 질문에 포함된 첫 번째 숫자 (예: 거래량 상승률, 상위 개수, 이평선 기간 등)
    - "number_2": 질문에 포함된 두 번째 숫자 (예: 이평선 돌파율)

    ## 예시 ##
    질문: 삼성전자 어제 종가 얼마야?
    {{
        "intent": "get_price",
        "params": {{
            "company_name": "삼성전자",
            "date": "{(datetime.date.today() - datetime.timedelta(days=1)).strftime('%Y-%m-%d')}"
        }}
    }}
    """
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"질문: {user_query}"}
    ]
    
    try:
        llm_response = call_hyperclova(messages)
        json_match = re.search(r'\{.*\}', llm_response, re.DOTALL)
        if not json_match:
            raise ValueError("LLM 응답에서 JSON 객체를 찾을 수 없습니다.")
        
        intent_data = json.loads(json_match.group())
        return intent_data
    except (json.JSONDecodeError, ValueError) as e:
        print(f"LLM 응답 파싱 오류: {e}\n응답 내용: {llm_response}")
        return {"intent": "unknown", "params": {}}
    except HTTPException as e:
        raise e


def generate_final_answer_with_llm(user_query: str, tool_result: any, intent_data: dict) -> str:
    """Tool 실행 결과를 바탕으로 최종 답변 생성"""

    if tool_result is None or not tool_result:
        return "요청하신 조건에 맞는 종목을 찾지 못했거나 데이터를 가져오는 데 실패했습니다."

    ticker_company_map = {v: k for k, v in COMPANY_TICKER_MAP.items()}
    
    processed_result = tool_result
    if isinstance(tool_result, list):
        processed_result = [
            {**item, 'company_name': ticker_company_map.get(item.get('ticker'), item.get('ticker'))}
            for item in tool_result
        ]
    elif isinstance(tool_result, dict) and 'ticker' in tool_result:
        processed_result['company_name'] = ticker_company_map.get(tool_result['ticker'], tool_result['ticker'])

    system_prompt = """
    당신은 친절하고 유능한 금융 AI 비서입니다.
    사용자의 질문과 시스템이 찾아낸 데이터를 바탕으로, 한국어로 자연스럽고 이해하기 쉽게 답변을 생성해야 합니다.
    데이터를 단순히 나열하는 대신, 질문의 맥락에 맞게 문장을 완성해주세요.
    """
    
    user_prompt = f"""
    ## 사용자의 원본 질문
    "{user_query}"

    ## 시스템이 찾은 데이터
    {json.dumps(processed_result, ensure_ascii=False, indent=2)}

    ## 답변 생성
    위 정보를 바탕으로 사용자에게 최종 답변을 생성해주세요.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        final_answer = call_hyperclova(messages)
        return final_answer
    except HTTPException:
        return "답변을 생성하는 데 실패했습니다. 잠시 후 다시 시도해주세요."


# --- 5. API 서버 (FastAPI Application) ---
app = FastAPI()

@app.get("/agent")
async def handle_agent_query(request: Request):
    """대회 평가를 위한 메인 API 엔드포인트."""
    user_query = request.query_params.get('question')
    if not user_query:
        raise HTTPException(status_code=400, detail="'question' 파라미터가 필요합니다.")

    try:
        # 1. 의도 분석
        intent_data = analyze_intent_with_llm(user_query)
        intent = intent_data.get("intent")
        params = intent_data.get("params", {})
        print(f"Intent: {intent}, Params: {params}")

        # 2. 도구 실행
        tool_result = None
        if intent == "get_price":
            company_name = params.get("company_name")
            if company_name and company_name in COMPANY_TICKER_MAP:
                params['ticker'] = COMPANY_TICKER_MAP[company_name]
                tool_result = get_price_on_date(params['ticker'], params['date'])
            else:
                return JSONResponse(content={'answer': f"'{company_name}'에 해당하는 종목을 찾을 수 없습니다."})

        elif intent == "get_top_volume":
            tool_result = get_top_volume_stocks(params['date'], int(params.get('number_1', 10)))
        
        elif intent == "find_volume_increase":
            tool_result = find_volume_increase_stocks(params['date'], float(params.get('number_1', 15)))

        elif intent == "find_ma_crossover":
            tool_result = find_ma_crossover_stocks(params['date'], int(params.get('number_1', 50)), float(params.get('number_2', 10)))
        
        elif intent == "ambiguous_query":
            reason = params.get('reason', "질문이 모호합니다.")
            final_answer = f"질문을 더 명확하게 해주시겠어요? 예를 들어, '최근' 대신 '최근 1주일'과 같이 구체적인 기간을 명시해주시면 좋습니다. ({reason})"
            return JSONResponse(content={'answer': final_answer})

        else: # unknown
            final_answer = "죄송합니다. 질문의 의도를 파악하지 못했습니다. 더 명확하게 질문해주시겠어요?"
            return JSONResponse(content={'answer': final_answer})

        # 3. 답변 생성
        final_answer = generate_final_answer_with_llm(user_query, tool_result, intent_data)
        return JSONResponse(content={'answer': final_answer})

    except HTTPException as e:
        raise e
    except Exception as e:
        print(f"Internal Server Error: {e}")
        raise HTTPException(status_code=500, detail=f"서버 내부 오류 발생: {e}")


# --- 서버 실행 ---
if __name__ == "__main__":
    print("FastAPI 서버를 시작합니다. http://127.0.0.1:8000/docs 에서 API 문서를 확인하세요.")
    uvicorn.run(app, host="127.0.0.1", port=8000)
