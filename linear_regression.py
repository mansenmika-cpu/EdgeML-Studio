from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error

def train_and_evaluate(X_train, X_test, y_train, y_test, auto_tune=False, fit_intercept=True):
    best_params = {"fit_intercept": fit_intercept}
    cv_score = None

    if auto_tune:
        param_grid = {
            "alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
            "fit_intercept": [True, False]
        }
        search = GridSearchCV(Ridge(), param_grid=param_grid, scoring="r2", cv=5, n_jobs=-1)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        best_params = search.best_params_
        cv_score = search.best_score_
    else:
        model = LinearRegression(fit_intercept=fit_intercept)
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