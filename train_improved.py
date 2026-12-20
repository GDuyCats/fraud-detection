import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score

# Load data and split exactly like train_baseline.py (same random_state)
df = pd.read_csv("data/creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


def report(name, y_pred):
    """Print fraud caught, fraud missed, and false alarms in plain numbers."""
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print(f"{name}")
    print(f"  Fraud caught:  {tp} / {tp + fn}   (recall    = {recall_score(y_test, y_pred):.3f})")
    print(f"  Fraud missed:  {fn}")
    print(f"  False alarms:  {fp}   (precision = {precision_score(y_test, y_pred):.3f})")
    print()


# 1) Plain Logistic Regression (same as the baseline)
plain = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
plain.fit(X_train, y_train)
report("1) Logistic Regression (plain)", plain.predict(X_test))

# 2) class_weight="balanced": missing a fraud case now costs the model much more
balanced = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
)
balanced.fit(X_train, y_train)
report("2) Logistic Regression (balanced)", balanced.predict(X_test))

# 3) Random Forest: many decision trees voting together
forest = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
forest.fit(X_train, y_train)
report("3) Random Forest", forest.predict(X_test))

# 4) Threshold tuning: flag a transaction when fraud probability >= threshold
#    (the default predict() uses 0.5)
print("Random Forest at different thresholds:")
proba = forest.predict_proba(X_test)[:, 1]
for threshold in [0.5, 0.3, 0.2, 0.1]:
    report(f"   threshold = {threshold}", (proba >= threshold).astype(int))
