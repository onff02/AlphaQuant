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

## 5. 추가기능: 지능적 종합 정보 조회 시스탬: All-in-One Intelligence

### 기업 핵심 개요 및 펀더멘털 파악

yfinance 라이브러리를 통해 제공되는 방대한 기업 정보(info)를 실시간으로 가져옵니다. 이를 통해 LLM은 기업의 사업 모델(Business Summary), 속한 산업(Sector), 시가총액(Market Cap) 등 핵심적인 펀더멘털 정보를 답변에 활용합니다.

- 예시 사용자 질문: 카카오의 PER에 대해 알려줘

### 거래일 자동 보정

사용자가 주말이나 공휴일을 지정하여 질문하더라도, 시스템은 자동으로 가장 가까운 과거 거래일을 찾아내어 데이터를 조회합니다. 이는 사용자의 사소한 실수에 구애받지 않고 언제나 정확한 정보를 제공하는 **사용자 친화적 설계(User-Friendly Design)**의 핵심입니다.

### 종합 리포트 생성

복잡한 명령어 없이, 자연스러운 대화형 질문만으로 강력한 종합 리포트를 받아볼 수 있습니다.

- 예시 사용자 질문: "카카오에 대해 자세히 알려줘"
