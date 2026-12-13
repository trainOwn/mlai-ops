"""Optuna-tuned RandomForestRegressor on California housing, each trial logged to MLflow.
Usage: python 3_california_rf_optuna.py [n_trials]"""
import sys

import mlflow
import optuna
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://localhost:5000")  # needs `mlflow ui`/server running
mlflow.set_experiment("classic-ml")

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)


def objective(trial: optuna.Trial) -> float:
    params = {
        "rf_max_depth": trial.suggest_int("rf_max_depth", 3, 32),
        "rf_n_estimators": trial.suggest_int("rf_n_estimators", 50, 300),
        "rf_max_features": trial.suggest_float("rf_max_features", 0.2, 1.0),
    }
    with mlflow.start_run(run_name=f"trial-{trial.number}"):
        model = RandomForestRegressor(
            max_depth=params["rf_max_depth"],
            n_estimators=params["rf_n_estimators"],
            max_features=params["rf_max_features"],
            n_jobs=-1,
            random_state=42,
        ).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rmse = root_mean_squared_error(y_te, pred)
        mlflow.log_params(params)
        mlflow.log_metrics({"rmse": rmse, "mae": mean_absolute_error(y_te, pred), "r2": r2_score(y_te, pred)})
        mlflow.sklearn.log_model(model, name="model", input_example=X_te[:2], serialization_format="cloudpickle")
    return rmse


if __name__ == "__main__":
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    print("best", study.best_value, study.best_params)
