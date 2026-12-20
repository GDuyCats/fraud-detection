import pandas as pd

# Load the dataset
df = pd.read_csv("data/creditcard.csv")

# Basic shape: (rows, columns)
print("Shape:", df.shape)
print()

# Column names
print("Columns:", list(df.columns))
print()

# First 5 rows
print(df.head())
print()

# Class balance: 0 = normal, 1 = fraud
counts = df["Class"].value_counts()
print("Class counts:")
print(counts)
print()
print(f"Fraud ratio: {counts[1] / len(df) * 100:.3f}%")
print()

# Compare transaction amounts between normal and fraud
print("Amount statistics by class:")
print(df.groupby("Class")["Amount"].describe())
