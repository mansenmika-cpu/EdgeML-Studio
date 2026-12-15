import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score


def train_and_evaluate(X_train, X_test, y_train=None, y_test=None, auto_tune=False, n_clusters=3, init="k-means++", max_iter=300):
    # Combine train/test features for full unsupervised clustering evaluation if needed,
    # or fit on X_train and evaluate generalization on X_test
    best_params = {
        "n_clusters": n_clusters,
        "init": init,
        "max_iter": max_iter
    }
    cv_score = None

    if auto_tune:
        best_sil = -1.0
        best_k = 2
        best_model = None
        max_k = min(10, len(X_train) - 1)

        for k in range(2, max(3, max_k + 1)):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("kmeans", KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=max_iter, random_state=42))
            ])
            labels = pipe.fit_predict(X_train)
            if len(set(labels)) > 1:
                sil = silhouette_score(pipe["scaler"].transform(X_train), labels)
                if sil > best_sil:
                    best_sil = sil
                    best_k = k
                    best_model = pipe

        model = best_model
        best_params = {"n_clusters": best_k, "init": "k-means++", "max_iter": max_iter}
        cv_score = best_sil
    else:
        safe_k = min(n_clusters, max(2, len(X_train) - 1))
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=safe_k, init=init, n_init=10, max_iter=max_iter, random_state=42))
        ])
        model.fit(X_train)
        best_params["n_clusters"] = safe_k

    # Evaluate on X_test
    test_labels = model.predict(X_test)
    X_test_scaled = model["scaler"].transform(X_test)

    if len(set(test_labels)) > 1 and len(X_test) > len(set(test_labels)):
        test_sil = float(silhouette_score(X_test_scaled, test_labels))
    else:
        train_labels = model.predict(X_train)
        test_sil = float(silhouette_score(model["scaler"].transform(X_train), train_labels)) if len(set(train_labels)) > 1 else 0.0

    # Cluster sizes & original-scale centroids for dashboard inspection
    all_X = pd.concat([X_train, X_test], axis=0)
    all_labels = model.predict(all_X)
    cluster_counts = pd.Series(all_labels).value_counts().sort_index()

    centroids_unscaled = model["scaler"].inverse_transform(model["kmeans"].cluster_centers_)
    centroids_df = pd.DataFrame(
        centroids_unscaled,
        columns=X_train.columns,
        index=[f"Cluster {i}" for i in range(best_params["n_clusters"])]
    )

    return {
        "model": model,
        "exportable_model": model[-1],
        "is_clustering": True,
        "metric_name": "Silhouette Score",
        "metric_value": test_sil,
        "inertia": float(model["kmeans"].inertia_),
        "cv_score": cv_score,
        "best_params": best_params,
        "cluster_counts": cluster_counts,
        "centroids": centroids_df
    }