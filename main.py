# main.py
# 필요한 라이브러리를 설치합니다.
# pip install "fastapi[all]" uvicorn yfinance pandas scikit-learn pyarrow requests python-dotenv

import os
import datetime
import json
import requests
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, Request, HTTPException, Header
from typing import Annotated, Optional
from fastapi.responses import JSONResponse
import uvicorn
from dotenv import load_dotenv
import io
import re
import uuid
from data_cache import *
from signal_query import *
from conditional_query import *
from single_query import *
from llm_client import analyze_intent_with_llm, generate_final_answer_with_llm
import warnings
warnings.filterwarnings("ignore")

# .env 파일에서 환경 변수 로드 (API 키 관리를 위해)
load_dotenv()

# --- 5. API 서버 (FastAPI Application) ---
app = FastAPI()

@app.get("/agent")
async def handle_agent_query(
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
    request_id: Annotated[Optional[str], Header(alias="X-NCP-CLOVASTUDIO-REQUEST-ID")] = None
):
    """[업데이트됨] 대회 평가를 위한 메인 API 엔드포인트."""
    user_query = request.query_params.get('question')
    if not user_query:
        raise HTTPException(status_code=400, detail="'question' 파라미터가 필요합니다.")

    hyperclova_api_key = authorization
    try:
        # 1. 의도 분석
        intent_data_list = analyze_intent_with_llm(user_query, hyperclova_api_key, request_id)
        print("intent_data_list", intent_data_list)
        tool_result_list = []
        for intent_data in intent_data_list:
            intent = intent_data.get("intent")
            params = intent_data.get("params", {})
            print(f"Intent Analysis Result: {intent_data}")

            # 2. 도구 실행
            tool_result = None
            if intent == "get_price":
                company_name = params.get("company_name")
                if company_name and company_name in COMPANY_NAME_TO_TICKER:
                    params['ticker'] = COMPANY_NAME_TO_TICKER[company_name]
                    tool_result = get_price_on_date(params['ticker'], params['date'])
                else:
                    return JSONResponse(content={'answer': f"'{company_name}'에 해당하는 종목을 찾을 수 없습니다."})

            elif intent == "find_price_change":
                # 1. 함수의 결과를 'results_list' 변수에 먼저 할당합니다.
                results_list = find_price_change_stocks(
                    date=params['date'],
                    top_n=int(params.get('number_1', 100)),
                    change_type=params.get('change_type', 'increase'),
                    percentage_threshold=float(params.get('number_2', 0.0)),
                    market=params.get('market')
                )
                
                # 2. 할당된 변수를 사용하여 내용을 확인하고 tool_result를 생성합니다.
                if results_list is None:
                    results_list = []
                tool_result = {
                    "total_count": len(results_list),
                    "results": results_list
                }
            
            elif intent == "find_ma_crossover":
                tool_result = find_ma_crossover_stocks(
                    date=params['date'],
                    ma_period=int(params.get('number_1', 50)),
                    percentage_threshold=float(params.get('number_2', 0.0)),
                    top_n=int(params.get('number_3', 100)),
                    market=params.get('market')
                )

            elif intent == "find_rsi_stocks":
                tool_result = find_rsi_stocks(
                    date=params['date'],
                    rsi_threshold=int(params.get('number_1', 70)),
                    condition=params.get('condition', 'over'),
                    top_n=int(params.get('number_2', 100)),
                    market=params.get('market')
                )

            elif intent == "find_volume_surge":
                tool_result = find_volume_surge_stocks(
                    date=params['date'],
                    period=int(params.get('number_1', 20)),
                    surge_rate=int(params.get('number_2', 500)),
                    top_n=int(params.get('number_3', 100)),
                    market=params.get('market')
                )
            
            elif intent == "find_stocks_above_ma":
                tool_result = find_stocks_above_ma(
                    date=params['date'],
                    ma_period=int(params['number_1']),
                    top_n=int(params.get('number_2', 100)),
                    percentage_above=float(params.get('number_3', 0.0)), # 개선된 파라미터
                    market=params.get('market')
                )
            
            elif intent == "find_ma_cross_signal":
                tool_result = find_ma_cross_signal(
                    date=params['date'],
                    short_ma=int(params['number_1']),
                    long_ma=int(params['number_2']),
                    cross_type=params['cross_type'],
                    top_n=int(params.get('number_3', 100)),
                    market=params.get('market')
                )
            
            # --- 신규 도구 실행 로직 추가 ---
            elif intent == "find_bollinger_band_touch":
                tool_result = find_bollinger_band_touch_stocks(
                    date=params['date'],
                    band=params.get('band', 'upper'),
                    top_n=int(params.get('number_1', 100)),
                    market=params.get('market')
                )
                
            elif intent =="find_cross_signal_period":
                tool_result = find_cross_signal_stocks_period(
                    start_date=params['start_date'],
                    end_date=params['end_date'],
                    cross_type=params['cross_type'],
                    short_ma=int(params.get('number_1', 5)),
                    long_ma=int(params.get('number_2', 20)),
                    top_n=int(params.get('top_n', 50)),
                    market=params.get('market')
                )

            elif intent == "count_cross_signal_period":
                company_name = params.get("company_name")
                if company_name and company_name in COMPANY_NAME_TO_TICKER:
                    ticker = COMPANY_NAME_TO_TICKER[company_name]
                    tool_result = count_cross_signal_period(
                        ticker=ticker,
                        start_date=params['start_date'],
                        end_date=params['end_date'],
                        cross_type=params['cross_type'],
                        short_ma=int(params.get('number_1', 5)),
                        long_ma=int(params.get('number_2', 20))
                    )
                elif not company_name: # 전체 종목에 대해 실행
                    print("회사 이름이 제공되지 않았습니다. 전체 종목에 대해 실행합니다.")
                    tool_result = []
                    for ticker in TICKER_INFO.keys():
                        result = count_cross_signal_period(
                                ticker=ticker,
                                start_date=params['start_date'],
                                end_date=params['end_date'],
                                cross_type=params['cross_type'],
                                short_ma=int(params.get('number_1', 5)),
                                long_ma=int(params.get('number_2', 20))
                            )
                        if result['count'] > 0:
                            tool_result.append({
                                'ticker': ticker,
                                'count': result['count'],
                            })
                            if len(tool_result) >= 50:  # 상위 50개 종목만 반환
                                break
                else:
                    return JSONResponse(content={'answer': f"'{company_name}'에 해당하는 종목을 찾을 수 없습니다."})

            elif intent == "find_daily_change":
                tool_result = find_price_change_stocks(
                    date=params['date'],
                    change_type=params.get('change_type'),
                    market=params.get('market'),
                    percentage_threshold=0.0,  # 등락률 기준을 0으로 설정
                    top_n=100
                )

            elif intent == "find_price_range":
                tool_result = find_stocks_by_price_range(
                    date=params['date'],
                    min_price=int(params['number_1']),
                    max_price=int(params.get('number_2')) if params.get('number_2') else None,
                    market=params.get('market')
                )
                
            elif intent == "find_volume_surge_vs_yesterday":
                tool_result = find_volume_change_stocks( # 함수 이름 변경
                    date=params['date'],
                    change_type='increase', # 'increase' 타입으로 고정
                    percentage_threshold=float(params.get('number_1', 100.0)),
                    market=params.get('market'),
                    top_n=100
                )

            elif intent == "find_absolute_volume":
                tool_result = find_stocks_by_absolute_volume(
                    date=params['date'],
                    min_volume=int(params['number_1']),
                    market=params.get('market')
                )

            elif intent == "find_volume_change":
                tool_result = find_volume_change_stocks(
                    date=params['date'],
                    top_n=int(params.get('top_n', 100)),
                    change_type=params.get('change_type', 'increase'),
                    percentage_threshold=float(params.get('percentage_threshold', 0.0)),
                    market=params.get('market')
                )

            elif intent == "find_stocks_by_combined_conditions":
                tool_result = find_stocks_by_combined_conditions(
                    date=params['date'],
                    price_change_type=params['price_change_type'],
                    price_threshold=float(params['price_threshold']),
                    volume_change_type=params['volume_change_type'],
                    volume_threshold=float(params['volume_threshold']),
                    market=params.get('market'),
                    top_n=int(params.get('top_n', 50))
                )

            # [신규 추가] 개별 종목 요약 정보 조회
            elif intent == "get_stock_detailed_info":
                company_name = params.get("company_name")
                ticker = COMPANY_NAME_TO_TICKER.get(company_name)
                if not ticker:
                     return JSONResponse(content={'answer': f"'{company_name}'에 해당하는 종목을 찾을 수 없습니다."})
                tool_result = get_stock_summary(
                    date=params['date'],
                    ticker=ticker,
                    market=params.get('market')
                )
            
            elif intent == "get_stock_price":
                tool_result = get_stock_price(
                    ticker=COMPANY_NAME_TO_TICKER[params["company_name"]],
                    date=params["date"],
                    price_type=params["price_type"].lower()      # open / close / high / low
                )

            elif intent == "get_stock_change_rate":
                tool_result = get_stock_change_rate(
                    ticker=COMPANY_NAME_TO_TICKER[params["company_name"]],
                    date=params["date"]
                )

            elif intent == "get_market_index":
                # index_name 예: "KOSPI", "KOSDAQ"
                index_symbol = "^KS11" if params["index_name"].upper() == "KOSPI" else "^KQ11"
                tool_result = get_market_index(
                    index_symbol=index_symbol,
                    date=params["date"]
                )

            elif intent == "get_transaction_amount":
                tool_result = get_transaction_amount(
                    date=params["date"],
                    market=params.get("market")      # None이면 전체
                )

            elif intent == "get_traded_stock_count":
                tool_result = get_traded_stock_count(
                    date=params["date"],
                    market=params.get("market")   # "KOSPI" 또는 "KOSDAQ"
                )

            elif intent == "get_rising_stock_count":
                tool_result = get_rising_stock_count(
                    date=params["date"],
                    market=params.get("market")
                )

            elif intent == "get_falling_stock_count":
                tool_result = get_falling_stock_count(
                    date=params["date"],
                    market=params.get("market")
                )

            elif intent == "get_top_n":
                tool_result = get_top_n(
                    date=params["date"],
                    n=int(params.get("n", 10)),
                    market=params.get("market"),
                    metric=params.get("metric", "change"),
                    change_type=params.get("change_type", "rise")
                )
            # … 앞부분 생략 …

            elif intent == "compare_two_stocks":
                tool_result = compare_two_stocks(
                    date=params["date"],
                    company_a=params["company_a"],
                    company_b=params["company_b"],
                    metric=params.get("metric", "close")       # close|volume|change_pct|market_cap
        )

            elif intent == "compare_market_index":
                tool_result = compare_market_index(
                    date=params["date"]
                )

            elif intent == "compare_market_change_rate":
                tool_result = compare_market_change_rate(
                    date=params["date"]
                )

            elif intent == "is_stock_change_above_market":
                tool_result = is_stock_change_above_market(
                    date=params["date"],
                    company_name=params["company_name"],
                    market=params.get("market")               # 선택적
                )

            elif intent == "get_stock_volume_rank":
                tool_result = get_stock_volume_rank(
                    date=params["date"],
                    company_name=params["company_name"],
                    market=params.get("market")               # 선택적
                )

            elif intent == "get_stock_volume_share":
                tool_result = get_stock_volume_share(
                    date=params["date"],
                    company_name=params["company_name"],
                    market=params.get("market")               # 선택적
                )

            elif intent == "ambiguous_query":
                reason = params.get('reason', "질문이 모호합니다.")
                final_answer = f"질문을 더 명확하게 해주시겠어요? ({reason})"
                return JSONResponse(content={'answer': final_answer})

            else: # unknown
                final_answer = "죄송합니다. 질문의 의도를 파악하지 못했습니다. 더 명확하게 질문해주시겠어요?"
                return JSONResponse(content={'answer': final_answer})

            print(f"Tool Execution Result: {tool_result}")
            tool_result_list.append(tool_result)

        # 3. 답변 생성
        final_answer = generate_final_answer_with_llm(user_query, tool_result_list, intent_data_list, hyperclova_api_key, request_id)
        return JSONResponse(content={'answer': final_answer})

    except HTTPException as e:
        raise e
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Internal Server Error: {e}")
        raise HTTPException(status_code=500, detail=f"서버 내부 오류 발생: {e}")


# --- 서버 실행 ---
if __name__ == "__main__":
    print("FastAPI 서버를 시작합니다. http://127.0.0.1:8000/docs 에서 API 문서를 확인하세요.")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)