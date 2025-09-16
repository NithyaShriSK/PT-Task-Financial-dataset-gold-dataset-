import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import numpy as np

def preprocess_data(df):
    # Fill missing values using backward fill and forward fill
    df = df.bfill().ffill()  

    # Convert date to datetime and extract features
    df["date"] = pd.to_datetime(df["date"])
    df["Day"] = df["date"].dt.day
    df["Month"] = df["date"].dt.month
    df["Year"] = df["date"].dt.year
    df.drop(columns=["date"], inplace=True)

    # Log transform specific columns
    for col in ["palladium high-low", "silver high-low", "oil high-low"]:
        if col in df.columns:
            df[col] = np.log1p(df[col])

    # Log transform skewed numeric columns
    for col in df.select_dtypes(include=np.number).columns:
        if df[col].skew() > 0.8 or df[col].skew() <= -0.9:
            df[col] = np.log1p(df[col])

    # Handle outliers using IQR and backfill
    for col in df.select_dtypes(include=np.number).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        df.loc[outlier_mask, col] = np.nan
        df[col] = df[col].bfill().ffill()

    # Impute remaining missing values
    imputer = SimpleImputer(strategy="mean")
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

    # Scale features
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df_imputed), columns=df_imputed.columns)

    return df_scaled, scaler
