import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

# 1) Load data
df = pd.read_csv("data/creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2) Split into train (60%), validation (20%), test (20%).
#    First cut off the test set, then split the rest into train and validation.
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42
)  # 0.25 of the remaining 80% = 20% of all data
print(f"Train:      {len(X_train)} rows, {y_train.sum()} fraud")
print(f"Validation: {len(X_val)} rows, {y_val.sum()} fraud")
print(f"Test:       {len(X_test)} rows, {y_test.sum()} fraud")
print()

# 3) Train the model on the training set only
model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

# 4) Pick the threshold on the VALIDATION set (the test set stays hidden).
#    We keep the threshold with the best F1 score (a balance of precision and recall).
val_proba = model.predict_proba(X_val)[:, 1]
print("Choosing threshold on validation set:")
best_threshold, best_f1 = 0.5, -1.0
for threshold in np.arange(0.1, 0.95, 0.05):
    pred = (val_proba >= threshold).astype(int)
    f1 = f1_score(y_val, pred)
    print(
        f"  threshold={threshold:.2f}  recall={recall_score(y_val, pred):.3f}  "
        f"precision={precision_score(y_val, pred, zero_division=0):.3f}  f1={f1:.3f}"
    )
    if f1 > best_f1:
        best_threshold, best_f1 = float(round(threshold, 2)), f1
print(f"\nChosen threshold: {best_threshold}")
print()

# 5) Final check on the TEST set, opened only once
test_pred = (model.predict_proba(X_test)[:, 1] >= best_threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()
print("Final result on test set:")
print(f"  Fraud caught:  {tp} / {tp + fn}   (recall    = {recall_score(y_test, test_pred):.3f})")
print(f"  Fraud missed:  {fn}")
print(f"  False alarms:  {fp}   (precision = {precision_score(y_test, test_pred):.3f})")
print()

# 6) Save the model together with its threshold and the expected column order
joblib.dump(
    {"model": model, "threshold": best_threshold, "features": list(X.columns)},
    "model.joblib",
)
print("Saved model to model.joblib")
