"""Practice 4 산출물 자동 확인 스크립트."""

from pathlib import Path

import joblib
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "sales_100k.csv"
EDA_FILE = BASE_DIR / "outputs" / "eda_dashboard.png"
MODEL_FILE = BASE_DIR / "models" / "sales_pipeline.joblib"
PLOTLY_FILE = BASE_DIR / "outputs" / "interactive_sales.html"
REQUIRED_COLUMNS = {"month", "region", "category", "amount"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def pass_message(message: str) -> None:
    print(f"[PASS] {message}")


def main() -> None:
    print("=== Practice 4 자가 검증 시작 ===")

    require(DATA_FILE.exists(), "data/sales_100k.csv 파일이 없습니다.")
    dataframe = pd.read_csv(DATA_FILE, nrows=20)
    missing = REQUIRED_COLUMNS - set(dataframe.columns)
    require(not missing, f"필수 컬럼이 없습니다: {sorted(missing)}")
    pass_message("데이터 파일과 필수 컬럼")

    require(EDA_FILE.exists() and EDA_FILE.stat().st_size > 0, "EDA PNG가 없습니다.")
    image = mpimg.imread(EDA_FILE)
    require(image.shape[0] >= 700 and image.shape[1] >= 1000, "EDA PNG 해상도가 너무 작습니다.")
    pass_message("2×2 EDA 대시보드 파일과 해상도")

    require(MODEL_FILE.exists() and MODEL_FILE.stat().st_size > 0, "모델 파일이 없습니다.")
    model = joblib.load(MODEL_FILE)
    require(isinstance(model, Pipeline), "저장된 객체가 sklearn Pipeline이 아닙니다.")

    sample = dataframe[["month", "region", "category"]].copy()
    sample["month_number"] = pd.to_datetime(
        sample["month"],
        errors="coerce",
        format="mixed",
    ).dt.month
    prediction_input = sample[["month_number", "region", "category"]].dropna().head(5)
    require(len(prediction_input) > 0, "모델 검증용 입력을 만들 수 없습니다.")
    predictions = model.predict(prediction_input)
    require(np.isfinite(predictions).all(), "모델 예측값에 비정상 값이 있습니다.")
    pass_message("Pipeline 저장, 재로딩과 예측")

    require(PLOTLY_FILE.exists() and PLOTLY_FILE.stat().st_size > 0, "Plotly HTML이 없습니다.")
    html = PLOTLY_FILE.read_text(encoding="utf-8")
    require("Plotly.newPlot" in html, "HTML에서 Plotly 차트를 찾을 수 없습니다.")
    require("지역과 카테고리별 총매출" in html, "HTML 차트 제목을 찾을 수 없습니다.")
    pass_message("Plotly HTML 내용")

    print("\n[SUCCESS] 모든 실습 체크포인트를 통과했습니다.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        print(f"[FAIL] {error}")
        raise SystemExit(1) from error
