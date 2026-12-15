import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def detect_task_type(y: pd.Series) -> str:
    """
    Infers whether the target column represents a 'classification' or 'regression' task.
    """
    if y.dtype == "object" or y.dtype.name in ["category", "bool"]:
        return "classification"
    
    # Numeric column with very few unique values is treated as classification
    unique_count = y.nunique(dropna=True)
    if unique_count <= 20 and pd.api.types.is_integer_dtype(y):
        return "classification"
        
    return "regression"


def load_and_preprocess_dataset(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    min_samples_per_class: int = 5,
    random_state: int = 42,
):
    """
    Cleans features, filters ultra-rare classes (Option A) to prevent CV/XGBoost
    contiguous label errors, encodes categorical variables, and splits into train/test sets.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Drop rows where target is missing
    data = df.dropna(subset=[target_col]).copy()

    # Drop ID-like columns that have all unique string values (except target)
    cols_to_drop = []
    for col in data.columns:
        if col == target_col:
            continue
        if data[col].dtype == "object" and data[col].nunique() == len(data):
            cols_to_drop.append(col)
    if cols_to_drop:
        data = data.drop(columns=cols_to_drop)

    y_raw = data[target_col]
    X_raw = data.drop(columns=[target_col])

    task_type = detect_task_type(y_raw)
    label_encoder = None
    dropped_classes = []

    if task_type == "classification":
        # Option A: Filter out ultra-rare classes with fewer than `min_samples_per_class` rows
        # so 3-fold/5-fold CV never creates folds with missing non-contiguous class indices.
        counts = y_raw.value_counts()
        rare_classes = counts[counts < min_samples_per_class].index.tolist()

        if rare_classes:
            dropped_classes = [str(c) for c in rare_classes]
            mask = ~y_raw.isin(rare_classes)
            X_raw = X_raw.loc[mask].copy()
            y_raw = y_raw.loc[mask].copy()

        if y_raw.nunique() < 2:
            raise ValueError(
                f"Target '{target_col}' has fewer than 2 valid classes after filtering "
                f"rare classes (< {min_samples_per_class} samples). Please choose another target column."
            )

        # Encode target into contiguous integers 0, 1, ..., K-1
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y_raw), index=y_raw.index, name=target_col)
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        valid_mask = y.notna()
        X_raw = X_raw.loc[valid_mask].copy()
        y = y.loc[valid_mask].copy()

    # Fill missing values in features
    for col in X_raw.columns:
        if pd.api.types.is_numeric_dtype(X_raw[col]):
            X_raw[col] = X_raw[col].fillna(X_raw[col].median())
        else:
            mode_val = X_raw[col].mode()
            fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
            X_raw[col] = X_raw[col].fillna(fill_val).astype(str)

    # One-hot encode categorical features (force int dtype for Pandas 2.x/3.x & m2cgen compatibility)
    X = pd.get_dummies(X_raw, drop_first=False, dtype=int)

    # Sanitize column names for XGBoost / LightGBM / C header generation
    X.columns = (
        X.columns.astype(str)
        .str.replace(r"[^a-zA-Z0-9_]", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    # Ensure unique column names after sanitization
    seen = {}
    new_cols = []
    for col in X.columns:
        if col in seen:
            seen[col] += 1
            new_cols.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            new_cols.append(col)
    X.columns = new_cols

    # Train/test split with safe stratification
    stratify_arg = None
    if task_type == "classification":
        min_count = pd.Series(y).value_counts().min()
        if min_count >= 2:
            stratify_arg = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )

    # Re-verify contiguous labels in y_train if any class was still lost on extreme test splits
    if task_type == "classification":
        train_classes = np.sort(y_train.unique())
        expected_classes = np.arange(len(train_classes))
        if not np.array_equal(train_classes, expected_classes):
            remap = {old: new for new, old in enumerate(train_classes)}
            y_train = y_train.map(remap)
            valid_test = y_test.isin(remap)
            X_test = X_test.loc[valid_test]
            y_test = y_test.loc[valid_test].map(remap)

    metadata = {
        "task_type": task_type,
        "feature_names": list(X.columns),
        "n_features": X.shape[1],
        "n_samples": len(X),
        "label_encoder": label_encoder,
        "class_names": list(label_encoder.classes_) if label_encoder is not None else None,
        "dropped_rare_classes": dropped_classes,
    }

    return X_train, X_test, y_train, y_test, metadata
