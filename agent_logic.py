# agent_logic.py

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import requests
import json
import os

# --- 설정 (Configuration) ---

# ⚠️ 실제 대회에서는 KOSPI 200 등 더 포괄적인 종목 리스트가 필요합니다.
# yfinance에서 국내 주식은 Ticker 뒤에 '.KS'(코스피) 또는 '.KQ'(코스닥)가 붙습니다.
TICKER_MAP = {
    "삼성전자": "005930.KS",
    "SK하이닉스": "000660.KS",
    "LG에너지솔루션": "373220.KS",
    "현대차": "005380.KS",
    "NAVER": "035420.KS",
    "카카오": "035720.KS",
}
# 검색 대상 전체 Ticker 리스트
SEARCH_TICKER_LIST = list(TICKER_MAP.values())

# --- HyperCLOVA X 연동 함수 ---

def call_hyperclova_for_intent(question: str) -> dict:
    """
    HyperCLOVA X를 호출하여 사용자의 질문 의도(intent)와 핵심 정보(entity)를 추출합니다.
    이 함수는 실제 대회 환경에 맞춰 API Key와 Endpoint를 설정해야 합니다.
    """
    # ⚠️ 이곳에 Naver Cloud Platform에서 발급받은 API Key와 정보를 입력해야 합니다.
    # 실제 운영 시에는 환경 변수 등을 통해 안전하게 관리하세요.
    clova_api_key = os.getenv("NCP_CLOVA_API_KEY") 
    clova_apigw_key = os.getenv("NCP_APIGW_API_KEY")
    request_id = "your-unique-request-id" # 필요시 고유 ID 생성
    
    # HyperCLOVA X 모델에 맞는 실제 엔드포인트로 변경해야 합니다.
    # 아래는 예시 URL입니다.
    url = "https://clovastudio.stream.ntruss.com/testapp/v1/chat-completions/HCX-002"

    # 프롬프트 엔지니어링: LLM이 질문을 분석하여 JSON 형식으로 답변하도록 유도합니다.
    prompt = f"""사용자의 질문을 분석하여 'intent'와 'entities'를 포함하는 JSON 객체를 반환해줘.
- intent 종류: 'get_price' (종가 조회), 'find_volume_increase' (거래량 급증 종목 검색), 'find_ma_breakout' (이동평균 돌파 종목 검색), 'ambiguous' (모호한 질문)
- entities: 질문에서 찾은 모든 관련 정보 (종목명, 날짜, 숫자 등)

질문: "{question}"

JSON:
"""

    headers = {
        "X-NCP-CLOVASTUDIO-API-KEY": clova_api_key,
        "X-NCP-APIGW-API-KEY": clova_apigw_key,
        "X-NCP-CLOVASTUDIO-REQUEST-ID": request_id,
        "Content-Type": "application/json; charset=utf-8",
    }
    
    data = {
        "messages": [{"role": "system", "content": prompt}],
        "topP": 0.8,
        "topK": 0,
        "maxTokens": 100,
        "temperature": 0.5,
        "repeatPenalty": 5.0,
        "stopBefore": [],
        "includeAiFilters": True,
    }

    try:
        # 실제 HyperCLOVA API 호출
        # response = requests.post(url, headers=headers, json=data).json()
        # intent_data = json.loads(response['result']['message']['content'])
        # return intent_data
        
        # ----- 아래는 API 호출을 Mocking한 예시입니다. 실제로는 위 코드를 사용하세요. -----
        if "종가" in question:
            return {"intent": "get_price", "entities": {"종목명": "삼성전자", "날짜": "2025-07-09"}}
        elif "거래량" in question and "이상 오른" in question:
            return {"intent": "find_volume_increase", "entities": {"숫자": 15}}
        elif "이동평균" in question and "돌파한" in question:
            return {"intent": "find_ma_breakout", "entities": {"날짜": "오늘", "이동평균": 50, "숫자": 10}}
        else:
            return {"intent": "ambiguous", "entities": {}}
        # ------------------------------------------------------------------------

    except Exception as e:
        print(f"HyperCLOVA 호출 오류: {e}")
        return {"intent": "error", "message": "AI 모델 호출에 실패했습니다."}


def call_hyperclova_for_final_answer(prompt: str) -> str:
    """처리된 데이터를 바탕으로 사용자에게 전달할 최종 답변 문장을 생성합니다."""
    # 위 `call_hyperclova_for_intent`와 유사하게 API 호출 로직을 구현합니다.
    # 이 함수는 데이터(e.g., ["삼성전자", "SK하이닉스"])를 받아 자연스러운 문장으로 만듭니다.
    
    # 실제 API 호출 대신 Mocking된 응답을 반환합니다.
    return f"네, 요청하신 결과입니다. {prompt}"


# --- 금융 데이터 처리 함수 (Task별 구현) ---

def handle_get_price(entities: dict):
    """Task 1: 특정 종목의 특정 날짜 종가 조회 [cite: 35]"""
    try:
        stock_name = entities.get("종목명", "")
        date_str = entities.get("날짜", datetime.now().strftime("%Y-%m-%d"))
        ticker = TICKER_MAP.get(stock_name)
        if not ticker:
            return f"{stock_name}에 해당하는 Ticker를 찾을 수 없습니다."

        # 날짜에 해당하는 데이터만 정확히 가져오기 위해 start와 end를 하루 간격으로 설정
        data = yf.download(ticker, start=date_str, end=(datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d"))
        if data.empty:
            return f"{stock_name}의 {date_str} 데이터가 없습니다."
        
        price = data['Close'].iloc[0]
        return f"{stock_name}의 {date_str} 종가는 {price:,.0f}원입니다."
    except Exception as e:
        return f"데이터 처리 중 오류 발생: {e}"

def handle_volume_increase(entities: dict):
    """Task 2: 전일 대비 거래량 급증 종목 검색 [cite: 38]"""
    try:
        percentage_increase = float(entities.get("숫자", 0))
        
        # 최근 2거래일 데이터 확보를 위해 5일 전부터 데이터 조회
        end_date = datetime.now()
        start_date = end_date - timedelta(days=5)
        data = yf.download(SEARCH_TICKER_LIST, start=start_date, end=end_date)
        
        if len(data['Volume']) < 2:
            return "비교할 거래일 데이터가 부족합니다."

        volume_data = data['Volume'].iloc[-2:] # 마지막 2개 거래일 데이터
        increase_ratio = (volume_data.iloc[1] - volume_data.iloc[0]) / volume_data.iloc[0] * 100
        
        # 조건에 맞는 종목 필터링
        increased_stocks_tickers = increase_ratio[increase_ratio >= percentage_increase].index.tolist()
        
        if not increased_stocks_tickers:
            return f"전일 대비 거래량이 {percentage_increase}% 이상 증가한 종목이 없습니다."
            
        # Ticker를 다시 한글 종목명으로 변환
        inverse_ticker_map = {v: k for k, v in TICKER_MAP.items()}
        increased_stocks_names = [inverse_ticker_map.get(t, t) for t in increased_stocks_tickers]
        
        return f"거래량이 {percentage_increase}% 이상 증가한 종목은 {', '.join(increased_stocks_names)} 입니다."
    except Exception as e:
        return f"데이터 처리 중 오류 발생: {e}"


def handle_ma_breakout(entities: dict):
    """Task 3: 이동평균선 상향 돌파 종목 검색 [cite: 40]"""
    try:
        ma_period = int(entities.get("이동평균", 50))
        breakout_percent = float(entities.get("숫자", 10))

        # 이동평균 계산을 위해 충분한 데이터 조회
        end_date = datetime.now()
        start_date = end_date - timedelta(days=ma_period + 60)
        data = yf.download(SEARCH_TICKER_LIST, start=start_date, end=end_date)

        close_prices = data['Close']
        ma = close_prices.rolling(window=ma_period).mean()

        last_close = close_prices.iloc[-1]
        last_ma = ma.iloc[-1]
        
        breakout_stocks_tickers = []
        for ticker in SEARCH_TICKER_LIST:
            # 주가와 이동평균 모두 유효한 값일 때만 비교
            if ticker in last_close and not pd.isna(last_close[ticker]) and ticker in last_ma and not pd.isna(last_ma[ticker]):
                if last_close[ticker] > last_ma[ticker] * (1 + breakout_percent / 100):
                    breakout_stocks_tickers.append(ticker)

        if not breakout_stocks_tickers:
            return f"{ma_period}일 이동평균선을 {breakout_percent}% 이상 상향 돌파한 종목이 없습니다."
        
        inverse_ticker_map = {v: k for k, v in TICKER_MAP.items()}
        breakout_stocks_names = [inverse_ticker_map.get(t, t) for t in breakout_stocks_tickers]

        return f"{ma_period}일 이동평균선을 {breakout_percent}% 이상 돌파한 종목은 {', '.join(breakout_stocks_names)} 입니다."
    except Exception as e:
        return f"데이터 처리 중 오류 발생: {e}"

# --- 메인 로직 실행 함수 ---

def process_question(question: str) -> str:
    """
    전체 프로세스를 총괄하는 메인 함수
    1. HyperCLOVA로 질문 의도 파악
    2. 의도에 맞는 Task 핸들러 호출
    3. 핸들러가 반환한 정보형 답변을 HyperCLOVA로 자연스러운 문장으로 변환 (선택사항)
    """
    
    # 1. LLM을 통해 질문 의도와 핵심 정보 파악
    intent_data = call_hyperclova_for_intent(question)
    intent = intent_data.get("intent")
    entities = intent_data.get("entities")
    
    raw_answer = ""
    
    # 2. 파악된 의도에 따라 적절한 함수 호출
    if intent == "get_price":
        raw_answer = handle_get_price(entities)
    elif intent == "find_volume_increase":
        raw_answer = handle_volume_increase(entities)
    elif intent == "find_ma_breakout":
        raw_answer = handle_ma_breakout(entities)
    elif intent == "ambiguous":
        # Task 4: 모호한 질문 처리. "최근", "많이" 등의 기준을 정의하고 답변해야 함 [cite: 44]
        # 예시: "최근 1개월간 20% 이상 상승한 종목을 알려드릴까요?" 와 같이 되묻는 로직 구현 가능 
        raw_answer = "어떤 기준으로 알려드릴까요? 예를 들어 '최근 1개월간 가장 많이 오른 종목'과 같이 구체적으로 질문해주세요."
    else:
        raw_answer = intent_data.get("message", "질문을 이해하지 못했습니다.")
        
    # 3. (선택사항) 가공된 답변을 다시 LLM에 넣어 최종 문장 생성
    # final_answer = call_hyperclova_for_final_answer(raw_answer)
    # 여기서는 가공된 답변을 바로 리턴합니다.
    final_answer = raw_answer
    
    return final_answer
