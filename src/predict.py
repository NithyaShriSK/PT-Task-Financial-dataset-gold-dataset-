import pandas as pd
from src.model import load_model

models, scaler = load_model()

def make_prediction(input_data: dict, model_name='RandomForest'):
    df = pd.DataFrame([input_data])
    df_scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
    pred = models[model_name].predict(df_scaled)
    return float(pred[0])
