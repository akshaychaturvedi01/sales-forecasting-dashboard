import pandas as pd
from src.forecasting import create_features

def test_create_features():
    df = pd.DataFrame({
        "Sales": [100, 120, 140, 160]
    })

    features = create_features(df)

    assert len(features) == 2
    assert features.iloc[0]["Previous_Sales"] == 120
    assert features.iloc[0]["Previous_2_Sales"] == 100