import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_data(df: pd.DataFrame, target_col: str, test_size: float = 0.2, random_state: int = 42):
    # 1. Remove ID-like columns so they don't act as misleading features
    id_cols = [c for c in df.columns if c.lower() == "id" and c != target_col]
    df_clean = df.drop(columns=id_cols)

    # 2. Drop rows where the target column (y) is missing (NaN)
    df_clean = df_clean.dropna(subset=[target_col]).copy()

    # 3. Separate features (X) and target (y)
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]

    # 4. One-hot encode categorical/text columns and fill missing numeric values with median
    X = pd.get_dummies(X, drop_first=True)
    X = X.fillna(X.median(numeric_only=True))

    # 5. Stratify train/test split only for classification targets
    stratify_target = y if (y.dtype == "object" or y.nunique() <= 20) else None

    try:
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_target
        )
    except ValueError:
        # Fallback if a rare class has fewer than 2 samples
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state
        )