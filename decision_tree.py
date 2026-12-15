import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, r2_score, mean_squared_error


def train_and_evaluate(X_train, X_test, y_train, y_test, auto_tune=False, criterion="gini", max_depth=6, min_samples_split=2):
    is_regression = pd.api.types.is_numeric_dtype(y_train) and y_train.nunique() > 20

    best_params = {
        "criterion": criterion,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split
    }
    cv_score = None

    if is_regression:
        reg_criterion = criterion if criterion in ["squared_error", "friedman_mse", "absolute_error", "poisson"] else "squared_error"
        best_params["criterion"] = reg_criterion

        if auto_tune:
            base_model = DecisionTreeRegressor(random_state=42)
            param_grid = {
                "criterion": ["squared_error", "friedman_mse", "absolute_error"],
                "splitter": ["best", "random"],
                "max_depth": [None, 3, 5, 7, 10, 15],
                "min_samples_split": [2, 5, 10, 15],
                "min_samples_leaf": [1, 2, 4, 6]
            }
            cv = KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=42)
            search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                scoring="r2",
                cv=cv,
                n_jobs=-1
            )
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params = search.best_params_
            cv_score = search.best_score_
        else:
            model = DecisionTreeRegressor(**best_params, random_state=42)
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        return {
            "model": model,
            "exportable_model": model,
            "metric_name": "Test R² Score",
            "metric_value": r2_score(y_test, y_pred),
            "mse": mean_squared_error(y_test, y_pred),
            "cv_score": cv_score,
            "best_params": best_params
        }

    # --- Classification Mode ---
    if auto_tune:
        base_model = DecisionTreeClassifier(random_state=42)
        param_grid = {
            "criterion": ["gini", "entropy", "log_loss"],
            "splitter": ["best", "random"],
            "max_depth": [None, 3, 5, 7, 10, 15],
            "min_samples_split": [2, 5, 10, 15],
            "min_samples_leaf": [1, 2, 4, 6],
            "class_weight": [None, "balanced"]
        }
        min_class_count = int(y_train.value_counts().min())
        if min_class_count >= 2:
            cv = StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=3, shuffle=True, random_state=42)

        search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            scoring="f1_weighted",
            cv=cv,
            n_jobs=-1
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        best_params = search.best_params_
        cv_score = search.best_score_
    else:
        model = DecisionTreeClassifier(**best_params, random_state=42)
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return {
        "model": model,
        "exportable_model": model,
        "metric_name": "Test Accuracy",
        "metric_value": accuracy_score(y_test, y_pred),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "cv_score": cv_score,
        "best_params": best_params,
        "report": classification_report(y_test, y_pred, output_dict=True)
    }