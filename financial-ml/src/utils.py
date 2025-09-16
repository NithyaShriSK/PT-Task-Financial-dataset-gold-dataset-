# src/preprocess.py
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

def load_csv(path):
    df = pd.read_csv(path)
    return df

def basic_cleaning(df):
    # drop unwanted cols and rows you used
    df = df.copy()
    df.drop(columns=["us_rates_%","CPI","GDP"], inplace=True, errors='ignore')
    df.dropna(how="all", inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    df["Day"] = df["date"].dt.day
    df["Month"] = df["date"].dt.month
    df["Year"] = df["date"].dt.year
    df.drop(columns=["date"], inplace=True)
    return df

def apply_log_if_skewed(df, threshold_pos=0.8, threshold_neg=-0.9):
    for col in df.select_dtypes(include=[np.number]).columns:
        skew = df[col].skew()
        if pd.notna(skew) and (skew > threshold_pos or skew <= threshold_neg):
            # avoid negative values for log1p
            if (df[col] > -1).all():
                df[col] = np.log1p(df[col].clip(lower=0))
    return df

def iqr_bfill_outliers(df):
    for col in df.select_dtypes(include=[np.number]).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        mask = (df[col] < lower) | (df[col] > upper)
        df.loc[mask, col] = np.nan
        df[col] = df[col].bfill().ffill()  # fallback ffill if bfill fails
    return df

def make_features_targets(df, target_cols):
    X = df.drop(columns=target_cols)
    y = df[target_cols]
    return X, y

def impute_and_scale(X_train, X_test, y_train=None, y_test=None, scaler=None):
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    imputer = SimpleImputer(strategy="mean")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    if scaler is None:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    else:
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    if y_train is not None:
        y_train = imputer.fit_transform(y_train)
    if y_test is not None:
        y_test = imputer.transform(y_test)

    return X_train, X_test, y_train, y_test, imputer, scaler
