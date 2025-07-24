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
NCP_CLOVA_API_KEY = os.getenv("NCP_CLOVA_API_KEY", "nv-2a1068829344404c819642f6fd066503N1Mj")
HYPERCLOVA_API_BASE_URL = "https://clovastudio.stream.ntruss.com/testapp/v3/chat-completions"
MODEL_ID = "HCX-005"

DATA_CACHE_DIR = "stock_data"
if not os.path.exists(DATA_CACHE_DIR):
    os.makedirs(DATA_CACHE_DIR)

# --- KRX에서 전체 Ticker 및 종목 정보 로딩 ---
def get_krx_market_data():
    """
    KRX 정보데이터시스템에서 전체 종목 티커, 이름, 시장 정보를 다운로드하고 캐싱합니다.
    """
    ticker_info_cache_file = "ticker_info.json"
    if os.path.exists(ticker_info_cache_file):
        print("Loading market data from cache.")
        with open(ticker_info_cache_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    print("Downloading all stock market data from KRX.")
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        otp_url = 'http://data.krx.co.kr/comm/fileDn/GenerateOTP/generate.cmd'
        down_url = 'http://data.krx.co.kr/comm/fileDn/download_csv/download.cmd'

        otp_params_kospi = {'mktId': 'STK', 'trdDd': datetime.date.today().strftime('%Y%m%d'), 'money': '1', 'csvxls_isNo': 'false', 'name': 'fileDown', 'url': 'dbms/MDC/STAT/standard/MDCSTAT01501'}
        otp = requests.get(otp_url, params=otp_params_kospi, headers=headers).text
        response_kospi = requests.post(down_url, data={'code': otp}, headers=headers)
        response_kospi.encoding = 'euc-kr'
        df_kospi = pd.read_csv(io.StringIO(response_kospi.text))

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
            row['yfinance_ticker']: {'company_name': row['종목명'], 'market': row['market']}
            for _, row in df_market.iterrows()
        }

        with open(ticker_info_cache_file, 'w', encoding='utf-8') as f:
            json.dump(ticker_info, f, ensure_ascii=False, indent=2)

        print(f"Saved {len(ticker_info)} tickers.")
        return ticker_info
    except Exception as e:
        print(f"Error downloading tickers from KRX: {e}")
        return {}

TICKER_INFO = get_krx_market_data()
COMPANY_NAME_TO_TICKER = {info['company_name']: ticker for ticker, info in TICKER_INFO.items()}


# --- 2. 데이터 핸들러 (Data Handler) ---
def get_stock_data(ticker: str) -> pd.DataFrame:
    """마스터 캐시를 사용하여 단일 종목의 전체 데이터를 가져옵니다."""
    master_cache_file = os.path.join(DATA_CACHE_DIR, f"{ticker}_master.parquet")
    
    if os.path.exists(master_cache_file):
        return pd.read_parquet(master_cache_file)

    print(f"Cache miss for {ticker}. Downloading full data.")
    try:
        full_start_date = "2023-01-01"
        full_end_date = datetime.date.today().strftime('%Y-%m-%d')
        # yfinance가 멀티레벨 컬럼을 반환하지 않도록 group_by='ticker'를 사용하지 않습니다.
        df_full = yf.download(ticker, start=full_start_date, end=full_end_date, progress=False)
        
        if df_full.empty or len(df_full.columns) == 0:
            pd.DataFrame().to_parquet(master_cache_file)
            return pd.DataFrame()
        
        if df_full.index.tz is not None:
            df_full.index = df_full.index.tz_localize(None)
        if not df_full.index.is_unique:
            df_full = df_full[~df_full.index.duplicated(keep='first')]

        df_full.to_parquet(master_cache_file)
        
        return df_full
    except Exception as e:
        print(f"Error processing {ticker}: {e}")
        return pd.DataFrame()

# --- 3. LLM 핸들러 및 코드 실행기 ---
def call_hyperclova(messages: list[dict]) -> str:
    """HyperClovaX Chat Completion API를 호출하는 함수"""
    headers = {'Authorization': f'Bearer {NCP_CLOVA_API_KEY}', 'Content-Type': 'application/json; charset=utf-8'}
    payload = {"model": MODEL_ID, "messages": messages, "maxTokens": 2048, "temperature": 0.0, "topP": 0.8, "includeAiFilters": False, "requestId": str(uuid.uuid4())}
    api_url = f"{HYPERCLOVA_API_BASE_URL}/{MODEL_ID}"
    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=90)
        response.raise_for_status()
        return response.json()["result"]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        print(f"HyperClova API Error: {e}")
        raise HTTPException(status_code=503, detail="LLM 서비스 호출에 실패했습니다.")

def generate_analysis_code_with_llm(user_query: str, previous_code: str | None = None, error_message: str | None = None) -> str:
    """사용자 질문을 기반으로 Pandas 분석 코드를 생성합니다. 오류 발생 시 자가 수정을 위해 이전 코드와 오류 메시지를 포함할 수 있습니다."""
    # --- [개선된 프롬프트] ---
    system_prompt = f"""
    당신은 사용자의 한국어 금융 질문을 Pandas 코드로 변환하는 Python 데이터 분석 전문가입니다.
    당신의 임무는 질문을 해결하는 실행 가능한 Python 코드 스니펫을 생성하는 것입니다.
    출력은 반드시 코드 블록 안에 있어야 하며, 다른 어떤 설명도 추가해서는 안 됩니다.

    ## 사용 가능한 데이터 구조 및 함수
    -   `TICKER_INFO`: 종목의 메타 정보(회사명, 시장)가 담긴 딕셔너리.
    -   `COMPANY_NAME_TO_TICKER`: 회사명을 티커로 변환하는 딕셔너리.
    -   `get_stock_data(ticker)`: 종목의 전체 시계열 데이터를 담은 DataFrame을 반환하는 함수.

    ## DataFrame 컬럼 정보
    -   `Open`, `High`, `Low`, `Close`, `Volume`

    ## ★★★ 매우 중요: 기술적 지표 직접 계산 ★★★
    -   **DataFrame에는 기본 5개 컬럼(`Open`, `High`, `Low`, `Close`, `Volume`)만 존재합니다.**
    -   질문을 해결하기 위해 이동평균(MA), RSI, 볼린저 밴드 등 **기술적 지표가 필요하다면, 반드시 코드 내에서 직접 계산해야 합니다.**

    ## ★★★ 절대 규칙: `ValueError` 오류 방지를 위한 안전한 데이터 조회 ★★★
    -   `ValueError: The truth value of a Series is ambiguous` 오류는 Pandas `Series` 객체에 직접 조건문을 사용할 때 발생합니다.
    -   이 오류를 피하려면, **반드시 `.item()` 메소드를 사용하여 `Series`에서 실제 숫자 값을 추출해야 합니다.**

    ### 경우 1: 특정 행(row)에서 값 조회 시
    1.  **행 필터링**: `rows = df[df.index == target_date]`
    2.  **존재 여부 확인**: `if not rows.empty:`
    3.  **단일 행 추출**: `row = rows.iloc[0]`
    4.  **`.item()`으로 값 추출**: `target_volume = row['Volume'].item()`
    5.  **조건문 사용**: `if target_volume > 10000:`

    ### 경우 2: 집계 함수(`.sum()`, `.mean()` 등) 결과 사용 시
    1.  **집계 함수 호출**: `avg_volume_series = df['Volume'].mean()`
    2.  **`.item()`으로 값 추출**: `avg_volume = avg_volume_series.item()`
    3.  **조건문 사용**: `if some_value > avg_volume:`

    ## 기타 규칙
    1.  `import pandas as pd`, `import datetime`을 포함한 모든 필수 라이브러리를 import 하세요.
    2.  결과는 반드시 `result` 변수에 저장해야 합니다.
    3.  결과는 리스트(종목 목록 등) 또는 단일 값(가격 등)이어야 합니다.
    4.  코드는 `pd.to_datetime`을 사용하여 날짜를 처리해야 합니다.
    5.  질문에 '오늘'이나 '어제'가 있으면 `{datetime.date.today()}` 와 `{datetime.date.today() - datetime.timedelta(days=1)}`를 사용하세요.

    ## [개선된 예제]
    -   질문: "오늘 거래량이 이전 20일 평균 거래량보다 500% 이상 급증한 종목을 알려줘"
    ```python
    import pandas as pd
    import datetime

    today_str = datetime.date.today().strftime('%Y-%m-%d')
    target_date = pd.to_datetime(today_str)
    surge_stocks = []

    for ticker in list(TICKER_INFO.keys())
        df = get_stock_data(ticker)
        if len(df) < 21: # 최소 21일 데이터 필요 (기준일 1일 + 이전 20일)
            continue

        # target_date 이전의 20개 거래일 데이터 선택
        df_before_target = df[df.index < target_date].tail(20)
        
        # target_date의 데이터 선택
        rows_on_target = df[df.index == target_date]

        # 데이터가 모두 존재하는지 확인
        if not rows_on_target.empty and len(df_before_target) == 20:
            try:
                # ★★★ 규칙 준수: .item() 사용 ★★★
                # 경우 2: 집계 함수 결과에서 .item()으로 스칼라 값 추출
                avg_volume = df_before_target['Volume'].mean()
                
                # 경우 1: 특정 행에서 .item()으로 스칼라 값 추출
                target_volume = rows_on_target.iloc[0]['Volume']

                # 0으로 나누기 방지
                if avg_volume > 0:
                    increase_rate = (target_volume / avg_volume) * 100
                    if increase_rate >= 500:
                        surge_stocks.append(TICKER_INFO[ticker]['company_name'])

            except Exception as e:
                # 데이터 형식 문제 등 예외 발생 시 해당 종목은 건너뜁니다.
                # print(f"Skipping {{ticker}} due to data issue: {{e}}")
                continue

    result = surge_stocks
    ```
    """
    
    if previous_code and error_message:
        user_content = f"""
        이전 시도에서 아래 코드를 생성했지만, 다음과 같은 오류가 발생했습니다.
        오류의 원인을 분석하고, 규칙을 참고하여 문제를 해결한 올바른 코드를 다시 생성해주세요.

        [기존 질문]
        {user_query}

        [오류가 발생한 코드]
        ```python
        {previous_code}
        ```

        [오류 메시지]
        {error_message}
        """
    else:
        user_content = f"질문: {user_query}"

    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}]
    llm_response = call_hyperclova(messages)
    code_match = re.search(r'```python\n(.*?)\n```', llm_response, re.DOTALL)
    if not code_match:
        if "import pandas" in llm_response:
            return llm_response
        raise ValueError("LLM이 유효한 Python 코드 블록을 생성하지 못했습니다.")
    return code_match.group(1)

def execute_analysis_code(code: str) -> any:
    """생성된 Python 코드를 안전하게 실행하고 결과를 반환합니다."""
    execution_scope = {
        "pd": pd,
        "TICKER_INFO": TICKER_INFO,
        "COMPANY_NAME_TO_TICKER": COMPANY_NAME_TO_TICKER,
        "get_stock_data": get_stock_data,
        "datetime": datetime,
    }
    try:
        exec(code, execution_scope)
        return execution_scope.get("result", "코드 실행 결과가 'result' 변수에 저장되지 않았습니다.")
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"코드 실행 오류:\n{error_details}")
        return f"분석 코드 실행 중 오류가 발생했습니다: {e}"

def generate_final_answer_with_llm(user_query: str, code_result: any) -> str:
    """코드 실행 결과를 바탕으로 최종 답변 생성"""
    if isinstance(code_result, list) and not code_result:
         return "요청하신 조건에 맞는 종목을 찾지 못했습니다."
    
    processed_result = code_result
    if isinstance(code_result, list):
        processed_result = [
            f"{COMPANY_NAME_TO_TICKER.get(item, item)} ({item})" if item in COMPANY_NAME_TO_TICKER else item
            for item in code_result
        ]

    system_prompt = "당신은 친절한 금융 AI 비서입니다. 사용자의 질문과 시스템이 찾은 데이터를 바탕으로, 한국어로 자연스럽고 이해하기 쉽게 답변을 생성해야 합니다."
    user_prompt = f"사용자 질문: \"{user_query}\"\n분석 결과: \"{processed_result}\"\n\n위 정보를 바탕으로 최종 답변을 생성해주세요."
    
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    
    try:
        return call_hyperclova(messages)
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

    max_retries = 3
    last_error = None
    analysis_code = None
    tool_result = None

    for attempt in range(max_retries):
        try:
            analysis_code = generate_analysis_code_with_llm(user_query, previous_code=analysis_code, error_message=last_error)
            print(f"--- 시도 {attempt + 1} ---")
            print(f"생성된 코드:\n{analysis_code}")

            tool_result = execute_analysis_code(analysis_code)
            print(f"실행 결과: {tool_result}")

            if isinstance(tool_result, str) and tool_result.startswith("분석 코드 실행 중 오류가 발생했습니다:"):
                last_error = tool_result
                tool_result = None
            else:
                print("코드 실행 성공.")
                break

        except Exception as e:
            last_error = str(e)
            print(f"시도 {attempt + 1} 실패: {last_error}")
            tool_result = None
    
    if tool_result is None:
        final_answer = f"죄송합니다. 요청을 처리하는 동안 반복적인 오류가 발생했습니다. 마지막 오류: {last_error}"
        return JSONResponse(content={'answer': final_answer})

    final_answer = generate_final_answer_with_llm(user_query, tool_result)
    return JSONResponse(content={'answer': final_answer})


# --- 서버 실행 ---
if __name__ == "__main__":
    print("FastAPI 서버를 시작합니다. http://127.0.0.1:8000/docs 에서 API 문서를 확인하세요.")
    uvicorn.run(app, host="127.0.0.1", port=8000)
