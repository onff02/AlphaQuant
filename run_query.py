# my_finance_bot/app/run_query.py
from llm_client import generate_code

if __name__ == "__main__":
    q = input("질문: ")
    result = generate_code(q)
    print("\n[LLM 반환]")
    print(result)
    # 팀원 A의 sandbox.executor.run(result) 로 넘기면 끝!
