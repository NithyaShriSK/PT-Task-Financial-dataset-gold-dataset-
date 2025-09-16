import joblib
import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd

def save_model(models_dict, scaler, path='src/models.pkl'):
    joblib.dump({'models': models_dict, 'scaler': scaler}, path)

def load_model(path='src/models.pkl'):
    data = joblib.load(path)
    return data['models'], data['scaler']

def log_model_mlflow(model, name, X_train=None, y_train=None):
    mlflow.set_experiment('financial_prediction')

    with mlflow.start_run(run_name=name):
        input_example = pd.DataFrame([X_train.iloc[0].to_dict()]) if X_train is not None else None

        mlflow.sklearn.log_model(
            sk_model=model,
            name=name,
            input_example=input_example
        )

        for param_name, param_value in model.get_params().items():
            mlflow.log_param(param_name, param_value)

        if X_train is not None and y_train is not None:
            y_pred = model.predict(X_train)
            mlflow.log_metric("MSE", mean_squared_error(y_train, y_pred))
            mlflow.log_metric("R2", r2_score(y_train, y_pred))
