import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from src.preprocess import preprocess_data
from src.model import save_model, log_model_mlflow

def train_model(csv_path='data/financial_regression.csv'):
    # Load dataset
    df = pd.read_csv(csv_path)

    # Features and multi-output targets
    X = df.drop(["gold close","palladium close","platinum close","oil close"], axis=1)
    y = df[["gold close","palladium close","platinum close","oil close"]]

    # Preprocess features
    X_processed, scaler = preprocess_data(X)

    # Handle NaNs in targets
    y = y.bfill().ffill()

    # Define models
    models = {
        'LinearRegression': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': MultiOutputRegressor(XGBRegressor(n_estimators=100, random_state=42, verbosity=0))
    }

    # Train and log models
    for name, model in models.items():
        model.fit(X_processed, y)

        # Log to MLflow with metrics, params, and input example
        log_model_mlflow(model, name, X_train=X_processed, y_train=y)

        print(f"{name} trained and logged to MLflow with metrics and parameters.")

    # Save models and scaler locally
    save_model(models, scaler)
    print("All models saved locally in 'src/models.pkl'.")

if __name__ == "__main__":
    train_model()
