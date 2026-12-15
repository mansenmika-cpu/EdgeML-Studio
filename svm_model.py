import pandas as pd
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, r2_score, mean_squared_error


def train_and_evaluate(X_train, X_test, y_train, y_test, auto_tune=False, C=1.0, kernel="rbf", gamma="scale"):
    is_regression = pd.api.types.is_numeric_dtype(y_train) and y_train.nunique() > 20

    best_params = {
        "C": C,
        "kernel": kernel,
        "gamma": gamma
    }
    cv_score = None

    if is_regression:
        if auto_tune:
            pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVR())])
            param_grid = {
                "svm__C": [0.1, 1.0, 10.0, 50.0],
                "svm__kernel": ["rbf", "linear", "poly"],
                "svm__gamma": ["scale", "auto"]
            }
            cv = KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=42)
            search = GridSearchCV(pipe, param_grid=param_grid, scoring="r2", cv=cv, n_jobs=-1)
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params = {k.replace("svm__", ""): v for k, v in search.best_params_.items()}
            cv_score = search.best_score_
        else:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVR(C=C, kernel=kernel, gamma=gamma))
            ])
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        return {
            "model": model,
            "exportable_model": model[-1],
            "metric_name": "Test R² Score",
            "metric_value": r2_score(y_test, y_pred),
            "mse": mean_squared_error(y_test, y_pred),
            "cv_score": cv_score,
            "best_params": best_params
        }

    # --- Classification Mode ---
    if auto_tune:
        pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVC(probability=True, random_state=42))])
        param_grid = {
            "svm__C": [0.1, 1.0, 5.0, 10.0, 50.0],
            "svm__kernel": ["rbf", "linear", "poly"],
            "svm__gamma": ["scale", "auto"],
            "svm__class_weight": [None, "balanced"]
        }
        min_class_count = int(y_train.value_counts().min())
        if min_class_count >= 2:
            cv = StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=3, shuffle=True, random_state=42)

        search = GridSearchCV(pipe, param_grid=param_grid, scoring="f1_weighted", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        best_params = {k.replace("svm__", ""): v for k, v in search.best_params_.items()}
        cv_score = search.best_score_
    else:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(C=C, kernel=kernel, gamma=gamma, probability=True, random_state=42))
        ])
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return {
        "model": model,
        "exportable_model": model[-1],
        "metric_name": "Test Accuracy",
        "metric_value": accuracy_score(y_test, y_pred),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "cv_score": cv_score,
        "best_params": best_params,
        "report": classification_report(y_test, y_pred, output_dict=True)
    }