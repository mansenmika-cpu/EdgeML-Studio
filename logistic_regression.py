from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report

def train_and_evaluate(X_train, X_test, y_train, y_test, auto_tune=False, C=1.0, max_iter=500):
    best_params = {"C": C, "max_iter": max_iter}
    cv_score = None

    if auto_tune:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=42))
        ])
        param_grid = {
            "clf__C": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
            "clf__solver": ["lbfgs", "liblinear"],
            "clf__class_weight": [None, "balanced"],
            "clf__max_iter": [500, 1000]
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="f1_weighted",
            cv=cv,
            n_jobs=-1
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        cv_score = search.best_score_
    else:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=max_iter, random_state=42))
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