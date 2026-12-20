# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions with scikit-learn, then serves the trained model through a FastAPI endpoint.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by Machine Learning Group - ULB (Kaggle).

- 284,807 transactions from European cardholders, of which only **492 are fraud (0.173%)**
- Features: `Time`, `Amount`, and `V1`–`V28` (PCA components the bank created to anonymize customer data)
- Label: `Class` (0 = normal, 1 = fraud)

The data is not included in this repo (150 MB). Download `creditcard.csv` from Kaggle and place it in `data/`.

## The main challenge: class imbalance

Because fraud is so rare, a model that always predicts "not fraud" reaches **99.83% accuracy while catching zero fraud cases**. Accuracy is therefore misleading here, so the models are evaluated with **recall** (share of real fraud caught) and **precision** (share of fraud alerts that are correct).

## Results

All models use the same stratified split. Test set: 56,962 transactions, 98 fraud.

| Model | Fraud caught | Missed | False alarms | Recall | Precision |
|---|---|---|---|---|---|
| Dummy (always "not fraud") | 0 | 98 | 0 | 0.000 | – |
| Logistic Regression | 62 | 36 | 13 | 0.633 | 0.827 |
| Logistic Regression (`class_weight="balanced"`) | 90 | 8 | 1,386 | 0.918 | 0.061 |
| Random Forest (threshold 0.5) | 80 | 18 | 5 | 0.816 | 0.941 |
| **Random Forest (threshold 0.35, final)** | **83** | **15** | **10** | **0.847** | **0.892** |

Key takeaways:

- **Balanced class weights** push recall up but flood the system with false alarms (precision 0.061), which shows the precision/recall trade-off.
- **Random Forest** improves recall and precision at the same time compared to Logistic Regression.
- The final decision **threshold (0.35) was chosen on a separate validation set** (best F1 score). The test set was used only once for the final result, so the reported numbers are not tuned on test data.

## Project structure

```
explore.py          # Look at the data and the class imbalance
train_baseline.py   # Dummy vs Logistic Regression
train_improved.py   # Balanced weights, Random Forest, threshold comparison
train_final.py      # Train/validation/test split (60/20/20), threshold selection, saves model.joblib
app.py              # FastAPI service that loads model.joblib
sample_fraud.json   # Example fraud transaction from the test set
sample_normal.json  # Example normal transaction from the test set
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python explore.py
python train_final.py           # creates model.joblib
uvicorn app:app --reload
```

Then open http://127.0.0.1:8000/docs and send `sample_fraud.json` to `POST /predict`:

```json
{ "fraud": true, "score": 0.97, "threshold": 0.35 }
```

## Possible improvements

- Try gradient boosting models (XGBoost, LightGBM)
- Use cross-validation instead of a single validation split
- Choose the threshold from the real cost of a missed fraud vs a false alarm

## Notes

Built with AI assistance (Claude) as a learning project. I ran every experiment and can explain each step and result.
