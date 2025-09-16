# train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import mlflow
import mlflow.sklearn
import glob
import logging

# ------------------------------
# Logging settings
# ------------------------------
logging.getLogger("uvicorn").setLevel(logging.WARNING)
logging.getLogger("mlflow").setLevel(logging.WARNING)
logging.getLogger("xgboost").setLevel(logging.WARNING)

# ------------------------------
# Preprocessing functions
# ------------------------------
def load_and_clean_data(path):
    df = pd.read_csv(path)
    # Drop unwanted columns
    df.drop(columns=["us_rates_%", "CPI", "GDP"], inplace=True, errors="ignore")
    df.dropna(inplace=True)
    # Date features
    df["date"] = pd.to_datetime(df["date"])
    df["Day"] = df["date"].dt.day
    df["Month"] = df["date"].dt.month
    df["Year"] = df["date"].dt.year
    df.drop(columns=["date"], inplace=True)
    return df

def make_features_targets(df, target_cols):
    X = df.drop(columns=target_cols)
    y = df[target_cols]
    return X, y

def preprocess_data(X_train, X_test, y_train=None, y_test=None):
    X_imputer = SimpleImputer(strategy="mean")
    X_train = X_imputer.fit_transform(X_train)
    X_test = X_imputer.transform(X_test)
    
    if y_train is not None and y_test is not None:
        y_imputer = SimpleImputer(strategy="mean")
        y_train = y_imputer.fit_transform(y_train)
        y_test = y_imputer.transform(y_test)
    else:
        y_train = y_test = None
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X_imputer, scaler

# ------------------------------
# Model training and MLflow logging
# ------------------------------
def train_and_log_models(X_train, X_test, y_train, y_test, experiment_name="Financial_Regression_Models"):
    models = {
        "Linear_Regression": LinearRegression(),
        "Random_Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient_Boosting": MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, random_state=42)),
        "AdaBoost": MultiOutputRegressor(AdaBoostRegressor(n_estimators=100, random_state=42)),
        "XGBoost": MultiOutputRegressor(XGBRegressor(n_estimators=100, random_state=42, verbosity=0))
    }

    mlflow.set_experiment(experiment_name)
    
    code_files = glob.glob("src/*.py")  # log all scripts in src/

    results = []
    
    for model_name, model in models.items():
        with mlflow.start_run(run_name=model_name):
            # Train
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Metrics
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Log params, metrics, and model
            mlflow.log_param("model_name", model_name)
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("r2", r2)
            
            mlflow.sklearn.log_model(
                sk_model=model,
                name=model_name,
                input_example=X_test[:5],
                code_path=code_files
            )
            
            print(f"{model_name} -> MSE: {mse:.4f}, R2: {r2:.4f}")
            results.append({"model": model_name, "mse": mse, "r2": r2})
    
    return pd.DataFrame(results)

# ------------------------------
# Main execution
# ------------------------------
if __name__ == "__main__":
    data_path = "../data/financial_regression.csv"  # Adjust as needed
    target_cols = ["gold close", "silver close", "palladium close", "oil close", "platinum close"]
    
    df = load_and_clean_data(data_path)
    X, y = make_features_targets(df, target_cols)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test, _, _ = preprocess_data(X_train, X_test, y_train, y_test)
    
    results_df = train_and_log_models(X_train, X_test, y_train, y_test)
    print("\nAll Model Results:\n", results_df)
