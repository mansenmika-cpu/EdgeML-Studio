import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, r2_score, mean_squared_error
from scipy.stats import randint, uniform


class XGBWrapper:
    """Wraps XGBClassifier + LabelEncoder so string target labels work seamlessly."""
    def __init__(self, estimator, encoder):
        self.estimator = estimator
        self.encoder = encoder
        self.classes_ = encoder.classes_

    def predict(self, X):
        preds = self.estimator.predict(X)
        return self.encoder.inverse_transform(preds.astype(int))

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.estimator.feature_importances_


def train_and_evaluate(X_train, X_test, y_train, y_test, auto_tune=False, n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8):
    is_regression = pd.api.types.is_numeric_dtype(y_train) and y_train.nunique() > 20

    best_params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample
    }
    cv_score = None

    param_distributions = {
        "n_estimators": randint(50, 350),
        "max_depth": [3, 4, 6, 8, 10],
        "learning_rate": uniform(0.01, 0.25),
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0]
    }

    if is_regression:
        if auto_tune:
            base_model = XGBRegressor(random_state=42, n_jobs=-1)
            cv = KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=42)
            search = RandomizedSearchCV(
                estimator=base_model,
                param_distributions=param_distributions,
                n_iter=25,
                scoring="r2",
                cv=cv,
                random_state=42,
                n_jobs=-1
            )
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params = {
                k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v))
                for k, v in search.best_params_.items()
            }
            cv_score = search.best_score_
        else:
            model = XGBRegressor(**best_params, random_state=42, n_jobs=-1)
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
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)

    if auto_tune:
        base_model = XGBClassifier(random_state=42, n_jobs=-1, eval_metric="logloss")
        min_class_count = int(np.bincount(y_train_enc).min())
        if min_class_count >= 2:
            cv = StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=3, shuffle=True, random_state=42)

        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_distributions,
            n_iter=25,
            scoring="f1_weighted",
            cv=cv,
            random_state=42,
            n_jobs=-1
        )
        search.fit(X_train, y_train_enc)
        raw_model = search.best_estimator_
        best_params = {
            k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v))
            for k, v in search.best_params_.items()
        }
        cv_score = search.best_score_
    else:
        raw_model = XGBClassifier(**best_params, random_state=42, n_jobs=-1, eval_metric="logloss")
        raw_model.fit(X_train, y_train_enc)

    wrapped_model = XGBWrapper(raw_model, le)
    y_pred = wrapped_model.predict(X_test)

    return {
        "model": wrapped_model,
        "exportable_model": raw_model,
        "metric_name": "Test Accuracy",
        "metric_value": accuracy_score(y_test, y_pred),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "cv_score": cv_score,
        "best_params": best_params,
        "report": classification_report(y_test, y_pred, output_dict=True)
    }