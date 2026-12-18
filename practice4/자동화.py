import schedule, time, logging
import pandas as pd
import 판교_5반_신주윤.py as main_check

def run_daily_report():
    try:
        # 여기에 일일 보고서 생성 및 전송 로직을 작성합니다.
        df=pd.read_csv('sales_100k.csv')  # 예시: CSV 파일 읽기
        main_check.clean_data(df)  # 예시: 데이터 전처리 함수 호출
        logging.info("일일 보고서 생성 및 전송 완료.")
    except Exception as e:
        logging.error(f"일일 보고서 생성 중 오류 발생: {e}")