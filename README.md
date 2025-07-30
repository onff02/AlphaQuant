# 2025 미래에셋증권 AI 페스티벌 - AI Tech 부문

**Team Name:** AlphaQuant    
**Team Members:** 유창우, 박찬우, 백승현

---

## 1. Agent Description

저희 Fin-Agent는 네이버 HyperCLOVA 언어 모델과 yfinance API의 시장 데이터를 활용하여 신뢰할 수 있고 정확한 금융 정보를 제공하도록 설계되었습니다.

![](./img/diagram.png)

우리의 아키텍처는 다음에 중점을 둡니다:
- **의도 인식:** HyperCLOVA를 사용하여 사용자의 질문을 정확하게 이해
- **빠른 응답:** yfinance 데이터를 캐싱하고, 이를 기반으로 답하여 빠른 응답을 유도
- **정확한 계산:** 신호 및 조건부 검색에 대한 재무 계산 수행
- **자연어 응답:** HyperCLOVA를 사용하여 명확하고 인간과 유사한 답변 생성

---

## 2. API 엔드포인트 및 사용 방법

에이전트는 다음 API 엔드포인트를 통해 액세스할 수 있습니다.

**`GET http://175.106.98.183/agent`**

사용 방법은 다음과 같습니다.

```bash
curl -X GET "http://175.106.98.183/agent?question="거래량이%20전날%20대비%2015%25%20이상%20오른%20종목을%20모두%20보여줘" \
 -H "Authorization: Bearer nv-..." \
 -H "X-NCP-CLOVASTUDIO-REQUEST-ID: 23ef..."
```

---

## 3. API 사용 예시

```python
import requests

URL = "http://175.106.98.183/agent"
API_KEY = "dummy-api-key-for-testing" # Evaluator will use their own key
REQUEST_ID = "dummy-request-id"

headers = {
    'Authorization': f'Bearer {API_KEY}',
    'X-NCP-CLOVASTUDIO-REQUEST-ID': f'{REQUEST_ID}'
}
params = {
    'question': '거래량이 전날 대비 15% 이상 오른 종목을 모두 보여줘'
}

response = requests.get(URL, headers=headers, params=params)

print(response.json())
```

### API Response 예시

```json
{
  "answer": "거래량이 전날 대비 15% 이상 증가한 종목: NVDA, TSLA"
}
```

---

## 4. 코드 실행 방법

1.  Clone the repository.
2.  Install dependencies: `pip install -r requirements.txt`
3.  Run the FastAPI server: `uvicorn main:app --host 0.0.0.0 --port 8000`

---
