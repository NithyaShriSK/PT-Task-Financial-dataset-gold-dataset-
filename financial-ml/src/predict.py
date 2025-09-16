# src/predict.py
import mlflow
import pandas as pd

def load_model(model_name: str, run_id: str):
    model_uri = f"runs:/{run_id}/{model_name}"
    return mlflow.sklearn.load_model(model_uri)

if __name__ == "__main__":
    # Example: load model and predict
    run_id = "YOUR_RUN_ID"
    model_name = "random_forest"
    model = load_model(model_name, run_id)

    df = pd.read_csv("data/financial_regression.csv").dropna().head(5)
    X = df.drop(columns=["gold close","silver close","palladium close","oil close","platinum close"])
    preds = model.predict(X)
    print("Predictions:\n", preds)
