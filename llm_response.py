# my_finance_bot/app/finance_agent.py

import pandas as pd
import requests
import uuid
from llm_client import API_URL, MODEL_ID, HEADERS

def respond_to_query_and_result(user_query: str, result: pd.Series | str) -> str:
    """
    사용자의 질의(user_query)와 파이썬 실행 결과(result)를
    HyperCLOVA LLM에 같이 전달해서, 질문에 맞는 자연어 답변을 반환합니다.
    """
    # 1) Series → 문자열
    if isinstance(result, pd.Series):
        data_str = result.to_string()
    else:
        data_str = str(result)

    # 2) 시스템 프롬프트
    system_prompt = (
        "당신은 금융 분야에 특화된 에이전트입니다. "
        "아래 사용자의 질문과 데이터를 참고하여, 질문에 정확히 답하는 자연스러운 한국어 문장을 반환해 주세요."
    )

    # 3) 메시지 구성
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_query.strip()},
        {"role": "user",   "content": "```plaintext\n" + data_str + "\n```"},
    ]

    # 4) API 호출 페이로드
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "maxTokens": 200,
        "temperature": 0.3,
        "topP": 0.85,
        "includeAiFilters": False,
        "requestId": str(uuid.uuid4()),
    }

    # 5) HyperCLOVA 호출
    resp = requests.post(
        f"{API_URL}/{MODEL_ID}",
        headers=HEADERS,
        json=payload,
        timeout=90
    )
    resp.raise_for_status()

    # 6) 응답 반환
    return resp.json()["result"]["message"]["content"].strip()


# ───────────────────────────────────────────────
# 사용 예시
if __name__ == "__main__":
    # 1) 사용자 질의
    user_q = "삼성전자의 2025-05-26 종가를 알려줘."

    # 2) 예시 Series
    serie = pd.Series(
        [54700.0],
        index=["005930.KS"],
        name=pd.to_datetime("2025-05-26")
    )

    # 3) 호출
    answer = respond_to_query_and_result(user_q, serie)
    print(answer)
    # → "2025년 5월 26일 기준 삼성전자(005930.KS)의 종가는 54,700원입니다. ..."
