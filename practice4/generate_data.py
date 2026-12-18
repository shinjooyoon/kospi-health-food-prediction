"""Practice 4 실행 검증용 합성 판매 데이터 생성기.

실제 수업 데이터가 없을 때만 사용합니다.
기존 data/sales_100k.csv는 자동으로 덮어쓰지 않습니다.

변경 이력
- 2026-08-04: 기존 파일 보호 기능을 포함한 배포본 작성
"""

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42
ROW_COUNT = 100_000
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "data" / "sales_100k.csv"


def main() -> None:
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            "data/sales_100k.csv가 이미 있습니다. "
            "기존 파일을 보호하기 위해 생성을 중단합니다."
        )

    rng = np.random.default_rng(RANDOM_STATE)

    months = np.array([f"2025-{month:02d}" for month in range(1, 13)])
    regions = np.array(["서울", "부산", "대구", "인천"])
    categories = np.array(["전자제품", "의류", "식품", "생활용품"])
    payment_methods = np.array(["신용카드", "간편결제", "계좌이체"])

    month = rng.choice(months, size=ROW_COUNT)
    region = rng.choice(regions, size=ROW_COUNT, p=[0.40, 0.30, 0.15, 0.15])

    category = np.empty(ROW_COUNT, dtype=object)
    category_probabilities = {
        "서울": [0.38, 0.24, 0.18, 0.20],
        "부산": [0.24, 0.27, 0.29, 0.20],
        "대구": [0.22, 0.31, 0.25, 0.22],
        "인천": [0.28, 0.20, 0.24, 0.28],
    }
    for region_name, probabilities in category_probabilities.items():
        mask = region == region_name
        category[mask] = rng.choice(
            categories,
            size=int(mask.sum()),
            p=probabilities,
        )

    payment_method = rng.choice(
        payment_methods,
        size=ROW_COUNT,
        p=[0.50, 0.35, 0.15],
    )
    age = rng.integers(20, 66, size=ROW_COUNT)
    visits = rng.poisson(lam=5, size=ROW_COUNT) + 1
    quantity = rng.integers(1, 6, size=ROW_COUNT)
    discount_rate = rng.choice(
        [0.00, 0.05, 0.10, 0.15, 0.20],
        size=ROW_COUNT,
    )

    month_number = pd.Series(month).str[-2:].astype(int).to_numpy()
    region_effect = pd.Series(region).map(
        {"서울": 25_000, "부산": 8_000, "대구": 2_000, "인천": 5_000}
    ).to_numpy()
    category_effect = pd.Series(category).map(
        {"전자제품": 90_000, "의류": 30_000, "식품": 8_000, "생활용품": 20_000}
    ).to_numpy()

    noise = rng.normal(0, 18_000, size=ROW_COUNT)
    amount = (
        35_000
        + month_number * 1_500
        + region_effect
        + category_effect
        + quantity * 7_000
        + visits * 800
        - discount_rate * 70_000
        + noise
    )
    amount = np.maximum(amount, 1_000)

    outlier_indices = rng.choice(ROW_COUNT, size=250, replace=False)
    amount[outlier_indices] *= rng.uniform(3.5, 5.0, size=len(outlier_indices))
    amount = np.round(amount, -2)

    dataframe = pd.DataFrame(
        {
            "order_id": np.arange(1, ROW_COUNT + 1),
            "month": month,
            "region": region,
            "category": category,
            "payment_method": payment_method,
            "age": age,
            "visits": visits,
            "quantity": quantity,
            "discount_rate": discount_rate,
            "amount": amount.astype(int),
        }
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"생성 완료: {OUTPUT_FILE.relative_to(BASE_DIR)}")
    print(f"데이터 크기: {dataframe.shape[0]:,}행 × {dataframe.shape[1]}열")
    print("이 데이터는 실행 검증을 위해 만든 합성 데이터입니다.")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as error:
        print(f"[생성 중단] {error}")
        raise SystemExit(1) from error
