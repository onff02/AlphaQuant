# my_finance_bot/app/llm_client.py
import os, uuid, requests, pathlib

# ① 프롬프트 템플릿 읽기  --------------------
with open("prompt.txt", "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

# ② 환경 변수 (dotenv 사용 시 자동 로드) ------
API_URL   = "https://clovastudio.stream.ntruss.com/testapp/v3/chat-completions"
MODEL_ID  = "HCX-DASH-002"
HEADERS = {
    "Authorization": "Bearer nv-2a1068829344404c819642f6fd066503N1Mj",  # 테스트 앱 API 키
    "Content-Type": "application/json; charset=utf-8",
}

# ③ generate_code 함수 -----------------------
def generate_code(user_query: str) -> str:
    """사용자 질문 → Python 코드(또는 재질문) 문자열 반환"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_query.strip()}
    ]
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "maxTokens": 400,
        "temperature": 0.2,
        "topP": 0.85,
        "includeAiFilters": False,
        "requestId": str(uuid.uuid4())
    }
    resp = requests.post(f"{API_URL}/{MODEL_ID}", headers=HEADERS,
                         json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()["result"]["message"]["content"].strip()
