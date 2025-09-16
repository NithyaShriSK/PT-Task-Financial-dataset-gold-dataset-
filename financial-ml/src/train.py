# src/train.py
from model import train_and_evaluate

if __name__ == "__main__":
    results_df = train_and_evaluate("data/financial_regression.csv")
    print("\nModel Performance:\n", results_df)
