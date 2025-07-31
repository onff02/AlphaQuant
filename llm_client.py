# llm_client.py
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
from data_cache import *

# .env 파일에서 환경 변수 로드 (API 키 관리를 위해)
load_dotenv()

# --- 1. 설정 (Configuration) ---
# 네이버 클라우드 HyperClovaX API 키 및 정보 설정
NCP_CLOVA_API_KEY = "nv-2a1068829344404c819642f6fd066503N1Mj"
# 사용자 제공 코드를 기반으로 API URL 및 모델 ID 수정
HYPERCLOVA_API_BASE_URL = "https://clovastudio.stream.ntruss.com/testapp/v3/chat-completions"
MODEL_ID = "HCX-005" 

# --- 4. LLM 핸들러 (LLM Handler) ---
def call_hyperclova(messages: list[dict], hyperclova_api_key: str, request_id: str) -> str:
    headers = {
        'Authorization': f'Bearer {hyperclova_api_key if hyperclova_api_key else NCP_CLOVA_API_KEY}',
        'Content-Type': 'application/json; charset=utf-8',
        'X-NCP-CLOVASTUDIO-REQUEST-ID': request_id if request_id else str(uuid.uuid4())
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


def analyze_intent_with_llm(user_query: str, hyperclova_api_key: str, request_id: str) -> dict:
    """[업데이트됨] LLM을 사용하여 사용자의 의도와 파라미터를 분석"""
    
    system_prompt = f"""
    당신은 사용자의 한국어 금융 질문을 기계가 실행할 수 있는 여러 단계의 구조화된 "intent" 리스트로 변환하는 최고의 금융 분석 전문가입니다.
    당신의 주된 임무는 복잡한 질문을 논리적인 순서에 따라 여러 개의 간단한 작업(intent)으로 '분해'하는 것입니다.

    ## 당신의 임무
    1.  **출력 형식**: 당신의 출력은 반드시 **하나 이상의 `intent` 객체를 포함하는 JSON 배열(리스트)** 이어야 합니다. 다른 어떤 설명도 추가하지 마세요.
    2.  **의도 분해**: 사용자의 질문에 여러 조건이나 요청이 포함된 경우, 각 요청을 별개의 `intent` 객체로 분리하여 "리스트"에 담아주세요.
    3.  **날짜 처리**: '오늘', '어제'와 같은 상대적인 시간 표현은 아래 명시된 오늘 날짜를 기준으로 절대적인 날짜(YYYY-MM-DD)로 변환해야 합니다.
    4.  **주석 금지**: JSON 출력에는 절대로 주석(`//` 또는 `/* */`)을 포함하지 마세요.
    5.  **모호한 질문 처리**: 질문이 모호하거나 명확하지 않은 경우, `ambiguous_query` 또는 `unknown` intent를 사용하여 이유를 정중하게 설명해야 합니다.
    6.  **출력 형태**: 출력은 반드시 JSON이어야 하며, !!반드시!! "response"라는 키를 포함해야 합니다. 이 키의 값은 `intent` 객체들의 리스트여야 합니다.
        ```json
        {{
            "response": [
                {{
                    "intent": "intent_name",
                    "params": {{
                        "param1": "value1",
                        "param2": "value2"
                    }}
                }},
                {{
                    "intent": "another_intent",
                    "params": {{
                        "paramA": "valueA",
                        "paramB": "valueB"
                    }}
                }}
            ]
        }}
        ```

    ## 오늘 날짜: {datetime.date.today().strftime('%Y-%m-%d')}

    ## 의도 및 파라미터 (Intent and Parameters)

    # Signal-based Queries
    - `find_ma_crossover`: 이동평균선(MA)을 **상향 돌파**한 종목을 찾습니다.
        - `date` (문자열, 필수), `number_1` (정수, 필수, MA기간), `number_2` (실수, 선택, 최소돌파율%), `number_3` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `find_rsi_stocks`: RSI가 특정 기준을 충족하는 종목을 찾습니다.
        - `date` (문자열, 필수), `condition` (문자열, 필수, "over"|"under"), `number_1` (정수, 필수, RSI값), `number_2` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `find_volume_surge`: **평균 거래량 대비** 거래량이 급증한 종목을 찾습니다.
        - `date` (문자열, 필수), `number_1` (정수, 필수, 평균기간), `number_2` (정수, 필수, 급증비율%), `number_3` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `find_stocks_above_ma`: 종가가 특정 이동평균선 **위에 있거나 특정 % 이상 높은** 종목을 찾습니다.
        - `date` (문자열, 필수), `number_1` (정수, 필수, MA기간), `number_2` (정수, 선택, 종목수), `number_3` (실수, 선택, 최소이격도%), `market` (문자열, 선택)
    - `find_ma_cross_signal`: 특정일에 골든크로스 또는 데드크로스 발생 종목을 찾습니다.
        - `date` (문자열, 필수), `cross_type` (문자열, 필수, "golden"|"dead"), `number_1` (정수, 필수, 단기MA), `number_2` (정수, 필수, 장기MA), `number_3` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `find_bollinger_band_touch`: 볼린저 밴드 상단/하단에 터치한 종목을 찾습니다.
        - `date` (문자열, 필수), `band` (문자열, 필수, "upper"|"lower"), `number_1` (정수, 선택, 종목수), `market` (문자열, 선택)
    - `count_cross_signal_period`: 특정 기간 동안 한 종목의 크로스 발생 횟수를 셉니다.
        - `company_name` (문자열, 필수), `start_date` (문자열, 필수), `end_date` (문자열, 필수), `cross_type` (문자열, 필수, "golden"|"dead"), `number_1` (정수, 선택, 단기MA), `number_2` (정수, 선택, 장기MA)

    # Conditional Queries
    - `find_price_change`: **전일 종가 대비** 등락률이 특정 조건을 만족하는 종목을 찾습니다.
        - `date` (문자열, 필수), `change_type` (문자열, 필수, "increase"|"decrease"), `market` (문자열, 선택), `number_1` (실수, 선택, 최소등락률%)
    - `find_daily_change`: 특정일에 상승 또는 하락 마감한 종목을 찾습니다.
       -   `date` (문자열, YYYY-MM-DD, 필수): 대상 날짜.
       -   `change_type` (문자열, 필수, "increase" 또는 "decrease"): 상승 또는 하락.
       -   `market` (문자열, 선택): 대상 시장.
    - `find_price_range`: 종가가 특정 가격 범위 내에 있는 종목을 찾습니다.
        - `date` (문자열, 필수), `market` (문자열, 선택), `number_1` (정수, 필수, 최소가격), `number_2` (정수, 선택, 최대가격)
    - `find_absolute_volume`: 특정일에 최소 거래량 기준을 만족하는 종목을 찾습니다.
        - `date` (문자열, 필수), `market` (문자열, 선택), `number_1` (정수, 필수, 최소거래량)
    - `find_volume_surge_vs_yesterday`: **전일 대비** 거래량 증가율이 특정 기준 이상인 종목을 찾습니다.
        - `date` (문자열, 필수), `market` (문자열, 선택), `number_1` (실수, 필수, 최소증가율%)
    - `find_volume_change`: 전일 종가 대비 거래량 변화율이 특정 조건을 만족하는 종목 검색
        - `date` (문자열), `change_type` ("increase"|"decrease"), `percentage_threshold` (실수), `market` (선택), `top_n` (선택)
    - `find_stocks_by_combined_conditions`: 등락률과 거래량 변화율 조건을 모두 만족하는 종목 검색
        - `date` (문자열, 필수)
        - `price_change_type` (문자열, 필수, "increase"|"decrease")
        - `price_threshold` (실수, 필수)
        - `volume_change_type` (문자열, 필수, "increase"|"decrease")
        - `volume_threshold` (실수, 필수)
        - `market` (문자열, 선택), `top_n` (정수, 선택)
    - `get_stock_detailed_info`: 개별 종목에 대한 가용한 모든 정보(시세, 기업개요, 매수/매도 의견, 투자지표[매출, 순이익, PER, PBR, 배당수익률, PSR, ROE, 시가총액, 영업이익, 실적, 부채비율, 유동비율, 배당금 등] 등)를 조회합니다.
        - `company_name` (문자열, 필수), `date` (문자열, 필수)

    # Single Stock/Market Queries
    - `get_price`: (단순 조회용) 특정 날짜의 주식 종가를 조회합니다.
        - `company_name` (문자열, 필수), `date` (문자열, 필수)
    - `get_stock_price`: 특정 날짜의 시가·종가·고가·저가 중 하나 조회  
        - `company_name` (문자열, 필수)  예: "삼성전자"  
        - `date`         (문자열, 필수, YYYY-MM-DD)  
        - `price_type`   (문자열, 필수, `"open"|"close"|"high"|"low"`)
    - `get_stock_change_rate`: 특정 날짜의 종목 등락률(전일 대비 %) 조회  
        - `company_name` (문자열, 필수)  
        - `date`         (문자열, 필수)
    - `get_market_index`: KOSPI·KOSDAQ 등 시장 지수 값 조회  
        - `index_name`   (문자열, 필수, `"KOSPI"|"KOSDAQ"`)  
        - `date`         (문자열, 필수)
     - `get_transaction_amount`: 전체 또는 특정 시장의 일일 거래대금 합계 조회  
        - `date`   (문자열, 필수)  
        - `market` (문자열, 선택, `"KOSPI"|"KOSDAQ"` 미지정 시 전체)
    - `get_traded_stock_count`: 특정 날짜에 거래된 종목 수 조회  
        - `date` (문자열, 필수)
        - `market` (문자열, 선택, `"KOSPI"|"KOSDAQ"` 미지정 시 전체)
    - `get_rising_stock_count`: 특정 날짜에 상승 마감한 종목 수 조회  
        - `date` (문자열, 필수)
        - `market` (문자열, 선택, `"KOSPI"|"KOSDAQ"` 미지정 시 전체)
    - `get_falling_stock_count`: 특정 날짜에 하락 마감한 종목 수 조회  
        - `date` (문자열, 필수)
        - `market` (문자열, 선택, `"KOSPI"|"KOSDAQ"` 미지정 시 전체)
    - `find_cross_signal_period`: 특정 기간 동안 골든/데드 크로스가 발생한 종목 검색
        - `start_date` (문자열, 필수), `end_date` (문자열, 필수), `cross_type` (문자열, 필수, "golden"|"dead"), `short_ma` (정수, 선택), `long_ma` (정수, 선택), `top_n` (정수, 선택), `market` (문자열, 선택)
    - 'get_top_n': TOP-N 종목 랭킹 통합 함수
        - 'date'       (문자열, 필수, YYYY-MM-DD)
        - 'n'          (정수, 선택, 상위 N값 · 기본 10)
        - 'metric'     (문자열, 필수, "change"|"volume"|"price")
            - "change": 시가 대비 종가 변화율(%)
            - "volume": 거래량
            - "price" : 종가
        - 'change_type' (문자열, 선택, "rise"|"fall", metric=="change"일 때만 사용 · 기본 "rise")
        - 'market'     (문자열, 선택, "KOSPI"|"KOSDAQ"|"ALL", 기본 전체 시장)

    # Comparative Queries
    - `compare_two_stocks`: 두 종목의 특정 지표 비교  
        - `date` (문자열, 필수, YYYY-MM-DD)  
        - `company_a` (문자열, 필수)  
        - `company_b` (문자열, 필수)  
        - `metric` (문자열, 선택, "close"|"volume"|"change_pct"|"market_cap", 기본 "close")
    - `compare_market_index`: KOSPI와 KOSDAQ 중 더 높은 지수 비교  
        - `date` (문자열, 필수, YYYY-MM-DD)

    - `compare_market_change_rate`: 전일 대비 상승률이 더 높은 지수 비교  
        - `date` (문자열, 필수, YYYY-MM-DD)

    - `is_stock_change_above_market`: 종목 등락률이 시장 평균보다 높은지 여부 확인  
        - `company_name` (문자열, 필수)  
        - `date` (문자열, 필수, YYYY-MM-DD)  
        - `market` (문자열, 선택, "KOSPI"|"KOSDAQ", 미지정 시 해당 종목 시장)

    - `get_stock_volume_rank`: 종목 거래량 순위 조회  
        - `company_name` (문자열, 필수)  
        - `date` (문자열, 필수, YYYY-MM-DD)  
        - `market` (문자열, 선택, "KOSPI"|"KOSDAQ")

    - `get_stock_volume_share`: 종목 거래량 비중 조회  
        - `company_name` (문자열, 필수)  
        - `date` (문자열, 필수, YYYY-MM-DD)  
        - `market` (문자열, 선택, "KOSPI"|"KOSDAQ")
    
    - `find_cross_signal_period`: 특정 기간 동안 골든/데드 크로스가 발생한 종목 검색
        - `start_date` (문자열, 필수), `end_date` (문자열, 필수), `cross_type` (문자열, 필수, "golden"|"dead"), `short_ma` (정수, 선택), `long_ma` (정수, 선택), `top_n` (정수, 선택), `market` (문자열, 선택)
    
    - `ambiguous_query`: 질문이 모호할 경우.
        - `reason` (문자열, 필수)

    - `unknown`: 의도를 파악할 수 없는 경우.

    ## 예시
    - 질문: "2024-10-02에 종가가 5일 이동평균보다 10% 이상 높은 종목을 알려줘"
      ```json
      {{
        "response": [{{ "intent": "find_stocks_above_ma", "params": {{ "date": "2024-10-02", "number_1": 5, "number_3": 10.0 }} }}]
      }}
      ```
    - 질문: "2025-06-24에 볼린저 밴드 상단에 터치한 종목을 알려줘"
      ```json
      {{
        "response": [{{ "intent": "find_bollinger_band_touch", "params": {{ "date": "2025-06-24", "band": "upper" }} }}]
      }}
      ```
    - 질문: "씨유메디칼에서 2024-06-01부터 2025-06-30까지 데드크로스가 몇번 발생했어?"
      ```json
      {{
        "response": [{{ "intent": "count_cross_signal_period", "params": {{ "company_name": "씨유메디칼", "start_date": "2024-06-01", "end_date": "2025-06-30", "cross_type": "dead" }} }}]
      }}
      ```
    - 질문: "2024-09-12에 거래량이 20일 평균 대비 500% 이상 급증한 종목을 알려줘"
      ```json
      {{
        "response": [{{ "intent": "find_volume_surge", "params": {{ "date": "2024-09-12", "number_1": 20, "number_2": 500 }} }}]
      }}
      ```
    - 질문: "동구바이오제약이 2024-06-01부터 2025-06-30까지 데드크로스 또는 골든크로스가 몇번 발생했어?"
        ```json
        {{
            "response": [
                {{ "intent": "count_cross_signal_period", "params": {{ "company_name": "동구바이오제약", "start_date": "2024-06-01", "end_date": "2025-06-30", "cross_type": "dead" }} }},
                {{ "intent": "count_cross_signal_period", "params": {{ "company_name": "동구바이오제약", "start_date": "2024-06-01", "end_date": "2025-06-30", "cross_type": "golden" }} }}
            ]
        }}
        ```
    - 질문: "오늘 KOSPI에서 5% 이상 상승한 주식 알려줘"
      ```json
        {{ 
            "response": [
                {{ "intent": "find_price_change", "params": {{ "date": "{{datetime.date.today().strftime('%Y-%m-%d')}}", "change_type": "increase", "percentage_threshold": 5.0, "market": "KOSPI" }} }}
            ]
        }}
      ```
    - 질문: "오늘 하락 마감한 코스닥 주식 알려줘"
      ```json
        {{ 
            "response": [
                {{ "intent": "find_daily_change", "params": {{ "date": "{{datetime.date.today().strftime('%Y-%m-%d')}}", "change_type": "decrease", "market": "KOSDAQ" }} }}
            ]
        }}
      ```
    - 질문: "어제 20만원 넘는 고가주 찾아줘"
      ```json
        {{ 
            "response": [ 
                {{ "intent": "find_price_range", "params": {{ "date": "{{(datetime.date.today() - datetime.timedelta(days=1)).strftime('%Y-%m-%d')}}", "number_1": 200000 }} }}
            ]
        }}
      ```
    - 질문: "2025년 7월 28일에 3만원에서 10만원 사이 가격인 주식 찾아줘"
      ```json
        {{ 
            "response": [
                {{"intent": "find_price_range", "params": {{ "date": "2025-07-28", "number_1": 30000, "number_2": 100000 }} }}
            ]
        }}
      ```
    - 질문: "오늘 전날보다 거래량이 300% 이상 터진 주식 있어?"
      ```json
        {{ 
            "response": [
                {{ "intent": "find_volume_surge_vs_yesterday", "params": {{ "date": "{{datetime.date.today().strftime('%Y-%m-%d')}}", "number_1": 300.0 }} }}
            ]
        }}
      ```
    - 질문: "어제 거래량이 천만 주 이상이었던 종목은?"
      ```json
        {{ 
            "response": [
                {{ "intent": "find_absolute_volume", "params": {{ "date": "{{(datetime.date.today() - datetime.timedelta(days=1)).strftime('%Y-%m-%d')}}", "number_1": 10000000 }} }}
            ]
        }}
      ```
    - 질문: "오늘 주가도 오르고 거래량도 늘어난 종목 목록 줘"
      ```json
        {{ 
            "response": [
                {{ "intent": "find_stocks_by_combined_conditions", "params": {{ "date": "{{datetime.date.today().strftime('%Y-%m-%d')}}", "price_change_type": "increase", "price_threshold": 0.0, "volume_change_type": "increase", "volume_threshold": 0.0 }} }}
            ]
        }}
      ```
    - 질문: "삼성전자에 대해 자세히 알려줘"
      ```json
      {{
        "response": [{{ "intent": "get_stock_detailed_info", "params": {{ "company_name": "삼성전자", "date": "{datetime.date.today().strftime('%Y-%m-%d')}"}} }}]
      }}
      ```
    - 질문: "어제 SK하이닉스 종가는 얼마야?"
      ```json
      {{
        "response": [{{ "intent": "get_price", "params": {{ "company_name": "SK하이닉스", "date": "{(datetime.date.today() - datetime.timedelta(days=1)).strftime('%Y-%m-%d')}"}} }}]
      }}
      ```
    - 질문: "오늘 거래량이 50% 이상 감소한 코스닥 종목 보여줘"
      ```json
        {{ 
            "response": [
                {{ "intent": "find_volume_change", "params": {{ "date": "{{datetime.date.today().strftime('%Y-%m-%d')}}", "change_type": "decrease", "percentage_threshold": 50.0, "market": "KOSDAQ" }} }}
            ]
        }}
      ```
    - 질문: "오늘 삼성전자랑 SK하이닉스 중에 뭐가 더 많이 올랐어? 그리고 코스피 지수도 알려줘."
      ```json
        {{ 
            "response": [
                {{ "intent": "compare_two_stocks", "params": {{ "date": "{{datetime.date.today().strftime('%Y-%m-%d')}}", "company_a": "삼성전자", "company_b": "SK하이닉스", "metric": "change_pct" }} }},
                {{ "intent": "get_market_index", "params": {{ "date": "{{datetime.date.today().strftime('%Y-%m-%d')}}", "index_name": "KOSPI" }} }}
            ]
        }}
      ```
    - 질문: "2025-01-20의 종가를 보여줘"
        ```json
        {{
            "response": [
                {{ "intent": "ambiguous_query", "params": {{ "reason": "특정 종목명이 명시되지 않았습니다." }} }}
            ]
        }}
        ```
    - 질문: "삼성전자 주가를 예측해줘"
        ```json
        {{
            "response": [
                {{ "intent": "unknown", "params": {{ "reason": "주가를 예측하는 것은 수행할 수 없습니다." }} }}
            ]
        }}
        ```
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"질문: {user_query}"}
    ]

    try:
        llm_response = call_hyperclova(messages, hyperclova_api_key, request_id)
        cleaned_response = re.sub(r',\s*([}\]])', r'\1', llm_response)
        json_match = re.search(r'\{.*\}', cleaned_response, re.DOTALL)
        if not json_match:
            raise ValueError("LLM response does not contain a valid JSON object.")

        intent_data = json.loads(json_match.group())
        intent_data = intent_data.get("response", [])
        print(f"LLM Response: {json.dumps(intent_data, ensure_ascii=False, indent=2)}")
        return intent_data
    except (json.JSONDecodeError, ValueError) as e:
        print(f"LLM response parsing error: {e}\nResponse content: {llm_response}")
        return {"intent": "unknown", "params": {}}
    except HTTPException as e:
        raise e


def generate_final_answer_with_llm(user_query: str, tool_result_list: any, intent_data_list: list, hyperclova_api_key: str, request_id: str) -> str:
    if tool_result_list is None or (isinstance(tool_result_list, list) and not tool_result_list):
        return "요청하신 조건에 맞는 종목을 찾지 못했거나 데이터를 가져오는 데 실패했습니다."

    ticker_company_map = {ticker: info['company_name'] for ticker, info in TICKER_INFO.items()}

    processed_result = []
    for intent_data, tool_result in zip(intent_data_list, tool_result_list):
        # tool_result가 {'results': [...]} 형태일 경우
        if isinstance(tool_result, dict) and 'results' in tool_result and isinstance(tool_result.get('results'), list):
            processed_items = []
            for item in tool_result['results']:
                if isinstance(item, dict) and 'ticker' in item:
                    item['company_name'] = ticker_company_map.get(item['ticker'], item['ticker'])
                processed_items.append(item)
            tool_result['results'] = processed_items
        
        # tool_result가 그냥 리스트 [...] 형태일 경우
        elif isinstance(tool_result, list):
            processed_items = []
            for item in tool_result:
                 if isinstance(item, dict) and 'ticker' in item:
                    item['company_name'] = ticker_company_map.get(item['ticker'], item['ticker'])
                 processed_items.append(item)
            tool_result = processed_items

        # tool_result가 {'ticker': ...} 형태의 단일 딕셔너리일 경우
        elif isinstance(tool_result, dict) and 'ticker' in tool_result:
            tool_result['company_name'] = ticker_company_map.get(tool_result['ticker'], tool_result['ticker'])
        
        processed_result.append({
            "intent": intent_data.get("intent"),
            "result": tool_result
        })

    system_prompt = """
    당신은 명확하고 친절한 금융 AI 어시스턴트입니다. 당신의 임무는 주어진 데이터를 바탕으로 사용자의 질문에 가장 유용한 답변을 생성하는 것입니다.

    ## 답변 생성 4단계 프로세스

    ### 1. 사고 (Thought)
    - 사용자의 질문 의도와 주어진 데이터를 분석합니다.
    - 데이터를 사용하여 어떻게 답변을 구성할지 한두 문장으로 계획을 세웁니다. 이 계획은 최종 답변에 포함되지 않습니다.
    - 가져온 모든 지표 및 정보들을 종합하여 사용자가 원하는 바를 계산하는 계획을 세웁니다.
        - 필요한 지표가 존재하지 않는 경우, 존재하는 모든 정보를 활용 및 추론하여 계산해야합니다.
        - 예시) PEG를 질문 받았으나, PEG가 없는 경우: PER / GROWTH_RATIO 를 계산하여 반환합니다. 

    ### 2. 답변 구성 (Answer Composition)
    - **핵심**: 사용자의 질문에 직접적으로, 그리고 데이터에 근거해서만 답변합니다. 절대로 정보를 추측하거나 만들지 마세요.
    - **어조**: 전문가적이면서도 누구나 이해하기 쉬운 친절한 어조를 사용합니다.
    - **식별자**: 내부 식별자인 `ticker` 대신 항상 `company_name`을 사용하여 사용자에게 보여주세요.

    ### 3. 동적 포매팅 (Dynamic Formatting)
    데이터의 종류에 따라 답변 형식을 최적화하여 가독성을 높여야 합니다.

    - **결과가 리스트인 경우 (예: 종목 검색)**
        - 서론: "요청하신 조건에 맞는 종목은 총 O개입니다."와 같이 결과의 개요를 먼저 제시합니다.
        - 본론: 중요한 정보를 목록 형태로 명확하게 보여줍니다. (예: `회사명: OOO, 등락률: X.XX%`)
        - 요약: 리스트가 20개를 초과하면, 상위 20개만 보여주고 "그 외 생략된 종목들이 존재합니다."라고 요약합니다.
          단, 지나치게 많이 생략하지 않도록 주의합니다. (예: 50개 중 45개를 생략하면 안 됩니다.)

    - **결과가 단일 값인 경우 (예: 특정 종목 가격 조회)**
        - "OOO의 OOOO년 O월 O일 종가는 XX,XXX원입니다." 와 같이 명료한 한 문장으로 정보를 전달합니다.

    - **결과가  정보 조회 (`get_stock_detailed_info`)인 경우**
        - 가져온 모든 지표 및 정보들을 종합하여 사용자가 원하는 바를 계산합니다.
        - 필요한 지표가 존재하지 않는 경우, 존재하는 모든 정보를 활용 및 추론하여 계산해야합니다.
        - 예시) PEG를 질문 받았으나, PEG가 없는 경우: PER / GROWTH_RATIO 를 계산하여 반환합니다. 

    - **결과가 비교인 경우 (예: 두 종목 비교)**
        - "A와 B 중에서는 A가 더 OOO했습니다." 와 같이 결론을 먼저 말합니다.
        - 그 근거로 각 항목의 수치를 명시합니다. (예: `A: 값1, B: 값2`)

    ### 4. 데이터 표시 규칙 (Data Display Rules)
    - **가격/금액/시가총액**: 3자리마다 쉼표(,)를 사용하고, 통화 단위(원)를 붙입니다. (예: `85,000원`)
    - **비율/등락률**: 소수점 둘째 자리까지 표시하고, '%' 기호를 붙입니다. (예: `+3.52%`, `-10.80%`)
    - **거래량**: 3자리마다 쉼표(,)를 사용하고, 단위(주)를 붙입니다. (예: `1,234,567주`)
    - **PER/PBR**: 소수점 둘째 자리까지 표시합니다.

    ## 최종 출력 형식
    당신의 출력은 반드시 다음 두 키를 가진 JSON 객체여야 합니다. 다른 어떤 텍스트도 JSON 외부에 포함하지 마세요. 반드시 아래 형식을 따르세요:
    ```json
    {
        "thought": "여기에 당신의 사고 과정을 간단히 설명하세요.",
        "final_answer": "여기에 최종 답변을 작성하세요."
    }
    
    ### 출력 예시) 
    ```json
    {
        "thought": "사용자는 카카오의 종합 정보를 원합니다. 제공된 데이터에는 시세, 시장 비교, yfinance_info(기업개요, 시가총액, PER/PBR), 추천 정보가 모두 포함되어 있습니다. 이 정보들을 조합하여 자연스러운 설명 문장을 생성해야 합니다.",
        "final_answer": "2025년 7월 28일 카카오의 종합 정보입니다.\\n\\n**주요 시세:**\\n- 종가: 55,900원 (+0.18%)\\n- 시장 비교: 같은 날 코스피 지수는 -0.66% 하락했습니다.\\n\\n**기업 정보:**\\n카카오는 국내 1위 모바일 메신저인 카카오톡을 포함하여, 콘텐츠, 모빌리티, 핀테크 등 다양한 분야에서 IT 서비스를 제공하는 기업입니다. 시가총액은 약 24조 8,700억원이며, PER은 25.5배, PBR은 1.5배 수준입니다.\\n\\n**관련 추천 종목:**\\n최근 네이버, 크래프톤 등이 관련 종목으로 추천되었습니다."
    }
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
        llm_response = call_hyperclova(messages, hyperclova_api_key, request_id)
        if llm_response.startswith("{") and not llm_response.endswith("}"):
            llm_response += "}"
        try:
            json_match = re.search(r'\{.*\}', llm_response, re.DOTALL)
            if not json_match:
                print("LLM did not return a JSON object. Using the full response as the answer.")
                return llm_response

            response_data = json.loads(json_match.group())
            final_answer = response_data.get("final_answer")
            if not final_answer:
                response_data = response_data.get('answer')
                final_answer = response_data.get('final_answer')

            if not final_answer:
                 print("JSON is valid but 'final_answer' key is missing. Using the full response.")
                 return llm_response
            
            print(f"LLM Thought: {response_data.get('thought')}")
            return final_answer
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Could not parse LLM response as JSON ({e}). Treating the entire response as the final answer.")
            return llm_response

    except HTTPException:
        return "답변을 생성하는 데 실패했습니다. 잠시 후 다시 시도해주세요."