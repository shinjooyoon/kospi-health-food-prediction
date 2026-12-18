# ============================================================
# 작성일자 : 2026-08-04
# 내용     :  실습 4: 시각화 4종 , 통계 검정, sklearn Pipeline 학습 및 저장, Plotly HTML 차트 생성

# ============================================================
"""Practice 4: 데이터 분석 및 AI 모델링 종합 실습.

sales_100k.csv를 읽어 EDA 시각화, 통계 검정, 머신러닝 Pipeline,
모델 저장과 Plotly HTML 차트 생성을 순서대로 수행합니다.

변경 이력
- 2026-08-04: 한글 글꼴 대체, p-value 표현, 경로와 검증 절차 보완
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import joblib
    import matplotlib
    # 그래프를 화면에 표시하지 않고 파일로 저장하기 위해 "Agg" 백엔드를 사용
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import scipy.stats as stats #통계 검정 - t-test, 카이제곱 검정
    import seaborn as sns
    from matplotlib import font_manager
    from matplotlib.ticker import StrMethodFormatter
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except ModuleNotFoundError as error:
    print(f"[패키지 오류] {error}", file=sys.stderr)
    print("python -m pip install -r requirements.txt 명령을 실행하세요.", file=sys.stderr)
    raise SystemExit(1) from error


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "sales_100k.csv"
MODEL_FILE = BASE_DIR / "models" / "sales_pipeline.joblib"
EDA_FILE = BASE_DIR / "outputs" / "eda_dashboard.png"
PLOTLY_FILE = BASE_DIR / "outputs" / "interactive_sales.html"

REQUIRED_COLUMNS = {"month", "region", "category", "amount"}
ALPHA = 0.05  #통계 검정 유의수준 기준
RANDOM_STATE = 42
VISUAL_SAMPLE_SIZE = 50_000 #최대 5만 건 샘플링하여 시각화

KOREAN_LABELS = {
    "amount": "매출액",
    "age": "연령",
    "visits": "방문 횟수",
    "quantity": "수량",
    "discount_rate": "할인율",
    "month_number": "월",
}


def print_title(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def prepare_directories() -> None:
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    EDA_FILE.parent.mkdir(parents=True, exist_ok=True)


def configure_chart_font() -> bool:
    """한글 글꼴을 적용하고, 없으면 영어 라벨 사용 여부를 반환합니다."""
    candidates = [
        "AppleGothic",
        "Malgun Gothic",
        "NanumGothic",
        "NanumBarunGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
    ]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    selected = next((name for name in candidates if name in installed), None)

    if selected is not None:
        plt.rcParams["font.family"] = selected
        plt.rcParams["axes.unicode_minus"] = False
        print(f"차트 글꼴: {selected}")
        return True

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    print("[안내] 한글 글꼴이 없어 차트 라벨을 영어로 표시합니다.")
    return False

#pvalue를 보기 좋게 문자열로 변환하는 함수
def format_pvalue(pvalue: float) -> str:
    if np.isnan(pvalue): #isnana()->is not a number, 즉 pvalue가 숫자가 아닌 경우
        return "계산 불가"
    if pvalue == 0.0 or pvalue < 1e-300:
        return "< 1e-300"
    return f"{pvalue:.6g}"

#데이터를 로딩하고 결측값 처리, 이상치 제거, 요약 통계를 반환하는 함수
def load_and_clean_data(file_path: Path) -> tuple[pd.DataFrame, dict[str, float | int]]:
    if not file_path.exists():
        raise FileNotFoundError(
            "data/sales_100k.csv를 찾을 수 없습니다. data 폴더에 파일을 배치하세요."
        )

    raw = pd.read_csv(file_path, low_memory=False)
    missing = sorted(REQUIRED_COLUMNS - set(raw.columns))
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {', '.join(missing)}")

    cleaned = raw.copy()
    for column in ["month", "region", "category"]:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned.loc[cleaned[column] == "", column] = pd.NA

    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")
    before_drop = len(cleaned)
    cleaned = cleaned.dropna(
        subset=["month", "region", "category", "amount"]
    ).copy()

    if cleaned.empty:
        raise ValueError("결측값 제거 후 분석할 데이터가 없습니다.")

    q1 = float(cleaned["amount"].quantile(0.25))
    q3 = float(cleaned["amount"].quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        raise ValueError("amount의 IQR이 0 이하입니다. 데이터 분포를 확인하세요.")

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    filtered = cleaned[
        cleaned["amount"].between(lower, upper, inclusive="both")
    ].copy()

    if filtered.empty:
        raise ValueError("IQR 이상치 제거 후 분석할 데이터가 없습니다.")

    summary = {
        "raw_rows": len(raw),
        "raw_columns": raw.shape[1],
        "invalid_rows": before_drop - len(cleaned),
        "cleaned_rows": len(cleaned),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper,
        "filtered_rows": len(filtered),
        "outlier_rows": len(cleaned) - len(filtered),
    }
    return filtered, summary


def add_month_columns(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    result = dataframe.copy()
    month_text = result["month"].astype("string")

    parsed_date = pd.to_datetime(month_text, errors="coerce", format="mixed")
    extracted_month = pd.to_numeric(
        month_text.str.extract(r"(\d{1,2})(?:\D*)$", expand=False),
        errors="coerce",
    ).astype("Float64")

    result["month_number"] = parsed_date.dt.month.astype("Float64").fillna(
        extracted_month
    )
    result.loc[~result["month_number"].between(1, 12), "month_number"] = pd.NA

    parsed_period = parsed_date.dt.to_period("M").astype("string")
    fallback_period = (
        result["month_number"].astype("Int64").astype("string").str.zfill(2) + "월"
    )
    result["month_period"] = parsed_period.fillna(fallback_period)
    result["month_sort"] = (
        parsed_date.dt.year.astype("Float64") * 100 + result["month_number"]
    ).fillna(result["month_number"])

    invalid_month_rows = int(
        result[["month_number", "month_period", "month_sort"]]
        .isna()
        .any(axis=1)
        .sum()
    )
    result = result.dropna(
        subset=["month_number", "month_period", "month_sort"]
    ).copy()

    if result.empty:
        raise ValueError("month 컬럼을 월 정보로 변환할 수 없습니다.")

    return result, invalid_month_rows


def select_numeric_columns(dataframe: pd.DataFrame) -> list[str]:
    preferred = [
        "amount",
        "age",
        "visits",
        "quantity",
        "discount_rate",
        "month_number",
    ]
    selected = [
        column
        for column in preferred
        if column in dataframe.columns and dataframe[column].nunique(dropna=True) > 1
    ]

    if len(selected) < 2:
        excluded = {"order_id", "id", "month_sort"}
        selected = [
            column
            for column in dataframe.select_dtypes(include="number").columns
            if column not in excluded and dataframe[column].nunique(dropna=True) > 1
        ][:8]

    if len(selected) < 2:
        raise ValueError("상관 히트맵에는 수치형 컬럼이 두 개 이상 필요합니다.")

    return selected[:8]


def chart_text(korean: bool) -> dict[str, str]:
    if korean:
        return {
            "distribution_title": "매출 분포와 KDE",
            "sales": "매출액",
            "frequency": "빈도",
            "box_title": "지역별 매출 박스플롯",
            "region": "지역",
            "monthly_title": "월별 총매출 추이",
            "month": "월",
            "total_sales": "총매출",
            "heatmap_title": "수치형 변수 상관 히트맵",
            "dashboard_title": "Practice 4 판매 데이터 EDA 대시보드",
        }
    return {
        "distribution_title": "Sales Distribution and KDE",
        "sales": "Sales Amount",
        "frequency": "Frequency",
        "box_title": "Sales by Region",
        "region": "Region",
        "monthly_title": "Monthly Total Sales",
        "month": "Month",
        "total_sales": "Total Sales",
        "heatmap_title": "Numeric Correlation Heatmap",
        "dashboard_title": "Practice 4 Sales EDA Dashboard",
    }


def create_eda_dashboard(dataframe: pd.DataFrame, korean: bool) -> None:
    labels = chart_text(korean)
    sample_size = min(len(dataframe), VISUAL_SAMPLE_SIZE)
    visual_data = dataframe.sample(sample_size, random_state=RANDOM_STATE)

    monthly_sales = (
        dataframe.groupby(["month_sort", "month_period"], as_index=False)
        .agg(total_amount=("amount", "sum"))
        .sort_values("month_sort")
    )
    numeric_columns = select_numeric_columns(dataframe)
    correlation = dataframe[numeric_columns].corr().rename(
        index=KOREAN_LABELS if korean else None,
        columns=KOREAN_LABELS if korean else None,
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    sns.histplot(
        data=visual_data,
        x="amount",
        kde=True,
        bins=40,
        color="steelblue",
        ax=axes[0, 0],
    )
    axes[0, 0].set_title(f"{labels['distribution_title']} ({sample_size:,})")
    axes[0, 0].set_xlabel(labels["sales"])
    axes[0, 0].set_ylabel(labels["frequency"])
    axes[0, 0].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    sns.boxplot(
        data=visual_data,
        x="region",
        y="amount",
        color="lightblue",
        ax=axes[0, 1],
    )
    axes[0, 1].set_title(labels["box_title"])
    axes[0, 1].set_xlabel(labels["region"])
    axes[0, 1].set_ylabel(labels["sales"])
    axes[0, 1].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0, 1].tick_params(axis="x", rotation=30)

    axes[1, 0].plot(
        monthly_sales["month_period"],
        monthly_sales["total_amount"],
        marker="o",
        linewidth=2,
    )
    axes[1, 0].set_title(labels["monthly_title"])
    axes[1, 0].set_xlabel(labels["month"])
    axes[1, 0].set_ylabel(labels["total_sales"])
    axes[1, 0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[1, 0].tick_params(axis="x", rotation=45)

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title(labels["heatmap_title"])

    fig.suptitle(labels["dashboard_title"], fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(EDA_FILE, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_statistical_tests(dataframe: pd.DataFrame) -> None:
    seoul = dataframe.loc[dataframe["region"] == "서울", "amount"].dropna()
    busan = dataframe.loc[dataframe["region"] == "부산", "amount"].dropna()

    if len(seoul) < 2 or len(busan) < 2:
        raise ValueError("t-test에는 서울과 부산 데이터가 각각 2건 이상 필요합니다.")

    t_statistic, t_pvalue = stats.ttest_ind(
        seoul,
        busan,
        equal_var=False,
        nan_policy="omit",
    )

    print("[독립표본 t-test: 서울과 부산의 평균 매출]")
    print(f"서울 데이터: {len(seoul):,}건, 평균: {seoul.mean():,.2f}")
    print(f"부산 데이터: {len(busan):,}건, 평균: {busan.mean():,.2f}")
    print(f"t 통계량: {t_statistic:.6f}")
    print(f"p-value: {format_pvalue(float(t_pvalue))}")
    if t_pvalue < ALPHA:
        print("해석: p-value < 0.05이므로 평균 매출 차이는 통계적으로 유의합니다.")
    else:
        print("해석: p-value >= 0.05이므로 평균 매출 차이는 통계적으로 유의하지 않습니다.")

    contingency = pd.crosstab(dataframe["region"], dataframe["category"])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        raise ValueError("카이제곱 검정에는 지역과 카테고리가 각각 2개 이상 필요합니다.")

    chi2, chi_pvalue, dof, expected = stats.chi2_contingency(contingency)
    print("\n[카이제곱 독립성 검정: 지역과 카테고리]")
    print(f"카이제곱 통계량: {chi2:.6f}")
    print(f"자유도: {dof}")
    print(f"p-value: {format_pvalue(float(chi_pvalue))}")
    print(f"기대빈도 최솟값: {expected.min():,.2f}")
    if chi_pvalue < ALPHA:
        print("해석: p-value < 0.05이므로 지역과 카테고리는 서로 독립이라고 보기 어렵습니다.")
    else:
        print("해석: p-value >= 0.05이므로 지역과 카테고리의 연관성은 통계적으로 유의하지 않습니다.")


def train_and_save_pipeline(dataframe: pd.DataFrame) -> tuple[float, bool]:
    numeric_features = ["month_number"]
    categorical_features = ["region", "category"]
    feature_columns = numeric_features + categorical_features

    # sklearn Pipeline을 사용하여 Ridge 회귀 모델을 학습하고 저장합니다.
    x = dataframe[feature_columns]
    y = dataframe["amount"]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", Ridge(alpha=1.0, solver="lsqr")),
        ]
    )

    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    score = float(pipeline.score(x_test, y_test))

    joblib.dump(pipeline, MODEL_FILE)
    loaded_pipeline = joblib.load(MODEL_FILE)
    loaded_predictions = loaded_pipeline.predict(x_test)
    prediction_match = bool(np.allclose(predictions, loaded_predictions))

    if not prediction_match:
        raise RuntimeError("모델 저장 전후의 예측 결과가 일치하지 않습니다.")

    print(f"학습 데이터: {len(x_train):,}건")
    print(f"평가 데이터: {len(x_test):,}건")
    print(f"테스트 R²: {score:.6f}")
    print(f"저장 전후 예측 일치: {prediction_match}")
    print(f"모델 저장: {MODEL_FILE.relative_to(BASE_DIR)}")

    return score, prediction_match

# Plotly 차트를 생성하고 HTML 파일로 저장하는 함수
def create_plotly_chart(dataframe: pd.DataFrame) -> None:
    summary = (
        dataframe.groupby(["region", "category"], as_index=False)
        .agg(total_amount=("amount", "sum"))
        .sort_values("total_amount", ascending=False)
    )

    figure = px.bar(
        summary,
        x="region",
        y="total_amount",
        color="category",
        barmode="group",
        title="지역과 카테고리별 총매출",
        labels={
            "region": "지역",
            "category": "카테고리",
            "total_amount": "총매출액(원)",
        },
        hover_data={"total_amount": ":,.0f"},
    )
    figure.update_layout(
        xaxis_title="지역",
        yaxis_title="총매출액(원)",
        legend_title="카테고리",
        font={"family": "Arial, Apple SD Gothic Neo, Malgun Gothic, NanumGothic, sans-serif", "size": 14},
    )
    figure.update_yaxes(tickformat=",")
    figure.write_html(PLOTLY_FILE, include_plotlyjs=True, full_html=True)

# 결과 파일 존재 여부와 크기를 확인하는 함수
def verify_outputs() -> None:
    required_files = [EDA_FILE, MODEL_FILE, PLOTLY_FILE]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError("생성되지 않은 결과 파일:\n- " + "\n- ".join(missing))

    for path in required_files:
        if path.stat().st_size == 0:
            raise ValueError(f"결과 파일이 비어 있습니다: {path}")
        print(f"[PASS] {path.relative_to(BASE_DIR)} ({path.stat().st_size:,} bytes)")


def main() -> None:
    prepare_directories()
    korean_font_available = configure_chart_font()

    print_title("1. 데이터 로딩과 IQR 이상치 처리")
    print(f"사용 데이터: {DATA_FILE.relative_to(BASE_DIR)}")
    dataframe, summary = load_and_clean_data(DATA_FILE)
    for key, value in summary.items():
        print(f"{key}: {value:,.2f}" if isinstance(value, float) else f"{key}: {value:,}")

    dataframe, invalid_month_rows = add_month_columns(dataframe)
    print(f"invalid_month_rows: {invalid_month_rows:,}")
    print(f"analysis_rows: {len(dataframe):,}")

    print_title("2. 2×2 EDA 대시보드")
    create_eda_dashboard(dataframe, korean_font_available)
    print(f"저장 완료: {EDA_FILE.relative_to(BASE_DIR)}")

    print_title("3. 통계 검정")
    run_statistical_tests(dataframe)

    print_title("4. sklearn Pipeline 학습과 저장")
    train_and_save_pipeline(dataframe)

    print_title("5. Plotly 인터랙티브 차트")
    create_plotly_chart(dataframe)
    print(f"저장 완료: {PLOTLY_FILE.relative_to(BASE_DIR)}")

    print_title("6. 최종 산출물 확인")
    verify_outputs()
    print("\n실습이 정상적으로 완료되었습니다.")


if __name__ == "__main__":
    try:
        main()
    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        OSError,
        pd.errors.ParserError,
    ) as error:
        print(f"\n[실행 오류] {error}", file=sys.stderr)
        raise SystemExit(1) from error
