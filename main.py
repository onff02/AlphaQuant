# main.py

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from typing import Optional

from llm_client import generate_code
from code_exe import execute_code
import time

# Create the FastAPI application
app = FastAPI()

@app.get("/agent")
async def handle_agent_request(
    request: Request,
    Authorization: Optional[str] = Header(None),
    X_NCP_CLOVASTUDIO_REQUEST_ID: Optional[str] = Header(None)
):
    """
    This is the main API endpoint for the agent evaluation. [cite: 64, 65]
    It receives a question and returns a structured answer.
    """
    # --- Authorization and Header Validation (As per spec) ---
    # The evaluation server will use its own key, but it's good practice to validate. [cite: 69]
    # if not Authorization or not Authorization.startswith("Bearer ") or not X_NCP_CLOVASTUDIO_REQUEST_ID:
    #     raise HTTPException(
    #         status_code=400,
    #         detail="Required headers are missing or invalid: 'Authorization' and 'X-NCP-CLOVASTUDIO-REQUEST-ID'"
    #     )

    # --- Question Parameter Extraction ---
    question = request.query_params.get('question')
    if not question:
        raise HTTPException(status_code=400, detail="The 'question' query parameter is missing.")

    print(f"Received Question: {question}")
    
    # --- Process the question using the agent logic ---
    # This call is where your agent's "brain" does its work.
    generated_code = generate_code(question)
    print(f"Generated Code: {generated_code}")

    generated_code = generated_code.replace("```python", "").replace("```", "")
    generated_code = generated_code.strip()  # Clean up any leading/trailing whitespace
    generated_code = generated_code.replace("    ", "")  # Remove any indentation spaces
    print(f"Cleaned Code: {generated_code}")

    time.sleep(20)

    execution_result = execute_code(generated_code)
    print(f"Execution Result: {execution_result}")

    
    
    # print(f"Generated Answer: {answer_text}")

    # --- Format the Response (As per spec) ---
    # The response must be a JSON object with an 'answer' key. [cite: 74]
    response_data = {
        "answer": execution_result
    }
    
    return response_data

# To run the server, use the command in your terminal:
# uvicorn main:app --host 0.0.0.0 --port 8000
# The --host 0.0.0.0 makes it accessible on your network.
# The evaluation server will call http://<YOUR_SERVER_IP>:8000/agent
# if __name__ == "__main__":
#     uvicorn.run(app, host="localhost", port=8000)
