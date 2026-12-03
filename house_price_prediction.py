"""Train a Linear Regression model on an Indian property-price CSV.

Expected input file: house_prices.csv in the same directory.
Required columns:
    Amount(in rupees), Price (in rupees), Carpet Area
"""
from pathlib import Path
import re
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_FILE = Path(__file__).with_name("house_prices.csv")
REQUIRED_COLUMNS = ["Amount(in rupees)", "Price (in rupees)", "Carpet Area"]


def parse_indian_price(value):
    """Convert values such as '75 Lac', '1.2 Cr' or '7500000' to rupees."""
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().lower().replace(",", "").replace("₹", "")
    match = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*(lac|lakh| lakhs|cr|crore|crores)?", text)
    if not match:
        return pd.to_numeric(text, errors="coerce")
    number = float(match.group(1))
    unit = (match.group(2) or "").strip()
    if unit in {"lac", "lakh", "lakhs"}:
        number *= 100_000
    elif unit in {"cr", "crore", "crores"}:
        number *= 10_000_000
    return number


def parse_area_sqft(value):
    """Convert supported carpet-area values to square feet."""
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().lower().replace(",", "")
    match = re.search(r"([0-9]*\.?[0-9]+)", text)
    if not match:
        return float("nan")
    area = float(match.group(1))
    if "sqm" in text or "sq.m" in text or "m²" in text:
        area *= 10.7639
    return area


def main():
    if not DATA_FILE.exists():
        sys.exit(
            "Dataset not found: house_prices.csv. Add a CSV with these columns: "
            + ", ".join(REQUIRED_COLUMNS)
        )

    data = pd.read_csv(DATA_FILE)
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        sys.exit("Missing required CSV column(s): " + ", ".join(missing))

    clean = pd.DataFrame({
        "Carpet_Area_sqft": data["Carpet Area"].apply(parse_area_sqft),
        "Price_numeric": data["Price (in rupees)"].apply(parse_indian_price),
        "Amount_numeric": data["Amount(in rupees)"].apply(parse_indian_price),
    }).dropna()

    if len(clean) < 5:
        sys.exit("At least 5 valid rows are required to train and evaluate the model.")

    features = clean[["Carpet_Area_sqft", "Price_numeric"]]
    target = clean["Amount_numeric"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    print("Indian House Price Prediction — Linear Regression")
    print(f"Rows used: {len(clean)}")
    print(f"Mean Absolute Error (MAE): ₹{mean_absolute_error(y_test, predictions):,.2f}")
    print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, predictions):,.2f}")
    print(f"R² Score: {r2_score(y_test, predictions):.4f}")


if __name__ == "__main__":
    main()
