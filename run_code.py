from code_exe import execute_code

# LLM이 생성한 코드가 저장된 파일명
CODE_FILENAME = "llm_gen_code.txt"

if __name__ == "__main__":
    try:
        # 1. 'llm_gen_code.txt' 파일을 열고 모든 줄을 리스트로 읽어옵니다.
        with open(CODE_FILENAME, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 2. (핵심) 각 코드 줄(line)의 앞쪽 공백(들여쓰기)을 lstrip()으로 모두 제거한 후,
        #    다시 하나의 완전한 코드 문자열로 합칩니다.
        #    이것이 들여쓰기 오류를 완벽하게 해결하는 부분입니다.
        cleaned_lines = [line.lstrip() for line in lines]
        code_from_file = "".join(cleaned_lines)
        
        print(f"'{CODE_FILENAME}' 파일에서 코드를 성공적으로 읽고 정리했습니다.")
        print("-" * 50)

        # 3. 정리된 코드를 execute_code 함수로 전달하여 실행합니다.
        result = execute_code(code_from_file)

        print("-" * 50)
        print("[최종 실행 결과]")
        print(result)

    except FileNotFoundError:
        print(f"오류: 실행할 코드 파일 '{CODE_FILENAME}'을 찾을 수 없습니다.")
    except Exception as e:
        print(f"스크립트 실행 중 예기치 않은 오류가 발생했습니다: {e}")