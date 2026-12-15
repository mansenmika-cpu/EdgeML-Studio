import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error


def train_and_evaluate(X_train, X_test, y_train=None, y_test=None, auto_tune=False, n_components=2, svd_solver="auto"):
    n_features = X_train.shape[1]
    max_possible = min(X_train.shape[0], n_features)

    if auto_tune:
        # Automatically retain 95% of total variance
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, svd_solver="full", random_state=42))
        ])
        model.fit(X_train)
        chosen_k = int(model["pca"].n_components_)
        best_params = {
            "n_components": f"{chosen_k} (95% variance threshold)",
            "svd_solver": "full"
        }
    else:
        safe_k = max(1, min(int(n_components), max_possible))
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=safe_k, svd_solver=svd_solver, random_state=42))
        ])
        model.fit(X_train)
        chosen_k = safe_k
        best_params = {
            "n_components": chosen_k,
            "svd_solver": svd_solver
        }

    pca_est = model["pca"]
    scaler = model["scaler"]

    # Transform train and test data, plus compute reconstruction MSE on X_test
    X_test_scaled = scaler.transform(X_test)
    X_test_pca = pca_est.transform(X_test_scaled)
    X_test_reconstructed = pca_est.inverse_transform(X_test_pca)
    recon_mse = float(mean_squared_error(X_test_scaled, X_test_reconstructed))

    explained_ratios = pca_est.explained_variance_ratio_
    total_explained = float(np.sum(explained_ratios))

    pc_names = [f"PC{i + 1}" for i in range(chosen_k)]
    variance_df = pd.DataFrame({
        "Explained Variance (%)": np.round(explained_ratios * 100, 2),
        "Cumulative Variance (%)": np.round(np.cumsum(explained_ratios) * 100, 2)
    }, index=pc_names)

    loadings_df = pd.DataFrame(
        pca_est.components_.T,
        index=X_train.columns,
        columns=pc_names
    )

    return {
        "model": model,
        "exportable_model": pca_est,
        "is_pca": True,
        "metric_name": "Explained Variance",
        "metric_value": total_explained,
        "mse": recon_mse,
        "cv_score": float(np.sum(explained_ratios)),
        "best_params": best_params,
        "variance_df": variance_df,
        "loadings_df": loadings_df,
        "pc_names": pc_names
    }