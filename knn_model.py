import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, r2_score, mean_squared_error


def train_and_evaluate(X_train, X_test, y_train, y_test, auto_tune=False, n_neighbors=5, weights="uniform", metric="minkowski"):
    is_regression = pd.api.types.is_numeric_dtype(y_train) and y_train.nunique() > 20

    best_params = {
        "n_neighbors": n_neighbors,
        "weights": weights,
        "metric": metric
    }
    cv_score = None

    # Cap k so it never exceeds the smallest cross-validation fold size
    max_k = max(1, min(25, len(X_train) // 2))
    k_candidates = [k for k in [1, 3, 5, 7, 9, 11, 15, 21] if k <= max_k] or [1]

    param_grid = {
        "knn__n_neighbors": k_candidates,
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan", "minkowski"]
    }

    if is_regression:
        if auto_tune:
            pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor())])
            cv = KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=42)
            search = GridSearchCV(pipe, param_grid=param_grid, scoring="r2", cv=cv, n_jobs=-1)
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params = {k.replace("knn__", ""): v for k, v in search.best_params_.items()}
            cv_score = search.best_score_
        else:
            safe_k = min(n_neighbors, len(X_train))
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsRegressor(n_neighbors=safe_k, weights=weights, metric=metric))
            ])
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        return {
            "model": model,
            "metric_name": "Test R² Score",
            "metric_value": r2_score(y_test, y_pred),
            "mse": mean_squared_error(y_test, y_pred),
            "cv_score": cv_score,
            "best_params": best_params
        }

    # --- Classification Mode ---
    if auto_tune:
        pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
        min_class_count = int(y_train.value_counts().min())
        if min_class_count >= 2:
            cv = StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=3, shuffle=True, random_state=42)

        search = GridSearchCV(pipe, param_grid=param_grid, scoring="f1_weighted", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        best_params = {k.replace("knn__", ""): v for k, v in search.best_params_.items()}
        cv_score = search.best_score_
    else:
        safe_k = min(n_neighbors, len(X_train))
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=safe_k, weights=weights, metric=metric))
        ])
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return {
        "model": model,
        "metric_name": "Test Accuracy",
        "metric_value": accuracy_score(y_test, y_pred),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "cv_score": cv_score,
        "best_params": best_params,
        "report": classification_report(y_test, y_pred, output_dict=True)
    }