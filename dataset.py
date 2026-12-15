import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_data(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
    min_samples_per_class: int = 5,
):
    # 1. Remove ID-like columns so they don't act as misleading features
    id_cols = [c for c in df.columns if c.lower() == "id" and c != target_col]
    df_clean = df.drop(columns=id_cols)

    # 2. Drop rows where the target column (y) is missing (NaN)
    df_clean = df_clean.dropna(subset=[target_col]).copy()

    # 3. Separate features (X) and target (y)
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]

    # 4. Option A: Filter out ultra-rare classes for classification targets (< 5 samples)
    # Prevents missing non-contiguous class labels during cross-validation in XGBoost
    is_classification = (
        y.dtype == "object"
        or y.dtype.name in ["category", "bool"]
        or y.nunique() <= 25
    )

    if is_classification:
        counts = y.value_counts()
        rare_classes = counts[counts < min_samples_per_class].index
        if len(rare_classes) > 0:
            mask = ~y.isin(rare_classes)
            X = X.loc[mask].copy()
            y = y.loc[mask].copy()

        if y.nunique() < 2:
            raise ValueError(
                f"Target '{target_col}' has fewer than 2 valid classes after filtering "
                f"rare classes (< {min_samples_per_class} samples). Please choose another target column."
            )

    # 5. One-hot encode categorical/text columns and fill missing numeric values with median
    X = pd.get_dummies(X, drop_first=True, dtype=int)
    X = X.fillna(X.median(numeric_only=True))

    # 6. Stratify train/test split for classification targets
    stratify_target = y if is_classification else None

    try:
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_target
        )
    except ValueError:
        # Fallback if a split still cannot be stratified cleanly
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state
        )