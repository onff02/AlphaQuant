# 2025 미래에셋증권 AI 페스티벌 - AI Tech 부문

**Team Name:** [Your Team Name]
**Team Members:** [List of Members]

---

## 1. Agent Description

Our Fin-Agent is designed to provide reliable and accurate financial information by leveraging the Naver HyperCLOVA language model and real-time market data from the yfinance API.

![](./img/diagram.png)

Our architecture focuses on:
-   **Intent Recognition:** Using HyperCLOVA to accurately understand the user's question.
-   **Reliable Data Fetching:** Robustly handling API calls to yfinance.
-   **Accurate Calculations:** Performing financial calculations for signals and conditional searches.
-   **Natural Language Response:** Using HyperCLOVA to generate clear, human-like answers.

---

## 2. API Endpoint for Evaluation

As required, our agent is accessible via the following API endpoint. [cite_start]The server will be active during the entire evaluation period (Aug 1, 08:00 - Aug 6, 23:59). [cite: 66, 68]

**`GET http://your.server.ip.address:8000/agent`**

---

## 3. API Usage Example

Here is an example of how to call our agent's API endpoint.

### [cite_start]cURL Example [cite: 97]

```bash
curl -X GET "[http://your.server.ip.address:8000/agent?question=거래량이%20전날%20대비%2015%25%20이상%20오른%20종목을%20모두%20보여줘](http://your.server.ip.address:8000/agent?question=거래량이%20전날%20대비%2015%25%20이상%20오른%20종목을%20모두%20보여줘)"\
 -H "Authorization: Bearer nv-..." \
 -H "X-NCP-CLOVASTUDIO-REQUEST-ID: 23ef..."
```

### [cite_start]Python `requests` Example [cite: 83]

```python
import requests

URL = "[http://your.server.ip.address:8000/agent](http://your.server.ip.address:8000/agent)"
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

### Example API Response [cite: 74]

```json
{
  "answer": "거래량이 전날 대비 15% 이상 증가한 종목: NVDA, TSLA"
}
```

---

## 4. How to Run Locally

1.  Clone the repository.
2.  Install dependencies: `pip install -r requirements.txt`
3.  Run the FastAPI server: `uvicorn main:app --host 0.0.0.0 --port 8000`

---
