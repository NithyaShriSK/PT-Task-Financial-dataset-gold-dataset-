# tests/test_model.py
from src.model import load_data

def test_load_data():
    df = load_data("data/financial_regression.csv")
    assert not df.empty, "Dataset should not be empty"
    assert "Year" in df.columns, "Year column should exist"
