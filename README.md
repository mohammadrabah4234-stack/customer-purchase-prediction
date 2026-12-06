# Customer Purchase Prediction

Predicts whether a customer will buy a product from their **age** and **estimated salary**, with a Streamlit web app for live predictions.

## Project structure

| File | Purpose |
|---|---|
| `data.csv` | 200 customers: `Age`, `EstimatedSalary`, `Purchased` (0/1) |
| `project_Costumer_PurchasePrediction.ipynb` | Exploration, cleaning and visualisation |
| `train.py` | Reproducible training: compares models, saves `model.pkl`, `scaler.pkl` and `reports/` |
| `app.py` | Streamlit app |
| `tests/` | Pytest tests for data and model |
| `.github/workflows/ci.yml` | Retrains and runs tests on every push |

## Quick start

```bash
pip install -r requirements.txt
python train.py          # retrain and regenerate reports/
pytest -q                # run tests
streamlit run app.py     # launch the app
```

## Method

1. Drop missing values and duplicates (the dataset has none).
2. 80/20 stratified train/test split, features standardised with `StandardScaler`.
3. Three models compared with 5-fold cross-validation on the training set: Logistic Regression, KNN and Random Forest.
4. The model with the best CV accuracy is selected and evaluated on the held-out test set.

## Results

| Model | CV accuracy |
|---|---|
| Logistic Regression | 0.881 ± 0.054 |
| KNN (k=5) | 0.963 ± 0.031 |
| **Random Forest** (selected) | 1.000 ± 0.000 |

The selected model scores 100% on the 40-sample test set (see `reports/metrics.json`, `confusion_matrix.png`, `roc_curve.png`, `decision_boundary.png`).

**Notes and limitations**
- The data is small (200 rows) and very cleanly separable, for example nobody under 30 buys, so perfect scores are likely optimistic and may not carry over to real customer data.
- Logistic Regression (a linear model) reaches only about 75% on the test set because the purchase boundary is not linear in age and salary. That is why a tree-based model was chosen.
- The app warns when inputs fall outside the training range (age 18-60, salary 20k-120k).

## Author

Mahmoud
