import io
import sys
from contextlib import redirect_stdout

def execute_code(code_string: str) -> str:
    """
    문자열 형태의 Python 코드를 입력받아 실행하고,
    print()로 출력되는 결과를 문자열로 반환합니다.
    """
    # 코드 실행 결과를 저장할 메모리 버퍼
    buffer = io.StringIO()
    
    try:
        # print() 함수의 출력이 콘솔 대신 버퍼로 향하도록 설정
        with redirect_stdout(buffer):
            # exec() 함수로 코드 문자열을 실행
            exec(code_string)
        
        # 버퍼에 저장된 실행 결과를 문자열로 가져옴
        execution_result = buffer.getvalue().strip()
        return execution_result
        
    except Exception as e:
        # 코드 실행 중 오류 발생 시, 오류 메시지를 반환
        error_message = f"코드 실행 중 오류 발생: {e.__class__.__name__}: {e}"
        return error_message