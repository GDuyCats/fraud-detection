import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load data
df = pd.read_csv("data/creditcard.csv")

# Features (X) and label (y)
X = df.drop(columns=["Class"])
y = df["Class"]

# Split 80% train / 20% test.
# stratify=y keeps the same fraud ratio (~0.17%) in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Train: {len(X_train)} rows, {y_train.sum()} fraud")
print(f"Test:  {len(X_test)} rows, {y_test.sum()} fraud")


def evaluate(name, model):
    """Train a model, then print accuracy, confusion matrix and per-class metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print()
    print("=" * 60)
    print(name)
    print("=" * 60)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=3, zero_division=0))


# Model 1: a "dumb" model that always predicts "not fraud"
evaluate("Dummy (always predicts 0)", DummyClassifier(strategy="most_frequent"))

# Model 2: Logistic Regression.
# The scaler is inside the pipeline, so it learns mean/std from training data only
# (fitting it on all data would leak test information into training).
evaluate(
    "Logistic Regression",
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
)
