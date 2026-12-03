# American House Price Prediction

A beginner-friendly machine learning project that predicts residential property prices from carpet area and a listed price-related feature using **Linear Regression**.

> **Dataset note:** The ZIP supplied for this project did not include the required `house_prices.csv` dataset. Add your own compatible dataset before running the model. This project is not the California Housing dataset.

## Project workflow

1. Load property data from `house_prices.csv`.
2. Convert Indian price formats such as `Lac` and `Cr` into numeric rupee values.
3. Convert carpet area into square feet.
4. Train a Linear Regression model with an 80/20 train-test split.
5. Evaluate predictions using MAE, MSE, and R².

## Dataset format

Place `house_prices.csv` in the project root. It must contain these columns:

- `Amount(in rupees)` — target property amount, e.g. `75 Lac` or `1.2 Cr`.
- `Price (in rupees)` — numeric or Indian-formatted price feature.
- `Carpet Area` — carpet area with a supported unit such as sqft or sq.m.

The original archive did not contain this CSV, so no dataset is included in this repository. Do not use a random or unrelated CSV without checking its columns and meaning.

## Setup

```bash
python -m venv .venv
```

Activate the environment:

- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies and run:

```bash
pip install -r requirements.txt
python house_price_prediction.py
```

## Model

The project uses scikit-learn's `LinearRegression` with `train_test_split(test_size=0.2, random_state=42)`. Results depend on the quality, size, and representativeness of the dataset.

## Limitations

- This is an educational baseline, not a professional property valuation service.
- The model only uses the features described above; location, property age, amenities, and market conditions are not represented.
- Predictions should not be used for financial or real-estate decisions without proper validation.

## License

MIT. See [LICENSE](LICENSE).
