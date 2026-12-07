import pandas as pd
import numpy as np
import time

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

from src.dataset_preparation import (
    prepare_dataset,
    create_cross_validation_splits,
    REGRESSION_TARGET
)

def evaluate_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)

    r2 = r2_score(y_true, y_pred)

    return {"MSE": mse, "R2": r2}

def evaluate_speed_baseline(test_df: pd.DataFrame):
    y_true = test_df[REGRESSION_TARGET]

    y_pred = test_df["v_Vel"]

    results = evaluate_regression(y_true, y_pred)

    return results

def train_linear_regression(data: dict):
    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train_reg"]
    y_test = data["y_test_reg"]

    model = LinearRegression()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = evaluate_regression(y_test, y_pred)

    return model, y_pred, results

RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]

def train_ridge_regression(data: dict, alpha: float):
    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train_reg"]
    y_test = data["y_test_reg"]

    model = Ridge(alpha=alpha)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = evaluate_regression(y_test, y_pred)

    return model, y_pred, results

LASSO_ALPHAS = [0.001, 0.01, 0.1, 0.5, 1.0]

def train_lasso_regression(data: dict, alpha: float):
    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train_reg"]
    y_test = data["y_test_reg"]

    model = Lasso(alpha=alpha, max_iter=10000, precompute=True)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = evaluate_regression(y_test, y_pred)

    return model, y_pred, results

def tune_regularization(train_df: pd.DataFrame, model_type: str, include_traffic: bool = True):
    if model_type == "ridge":
        alphas = RIDGE_ALPHAS
    elif model_type == "lasso":
        alphas = LASSO_ALPHAS
    else:
        raise ValueError("Invalid model type.")

    cv_splits = create_cross_validation_splits(train_df)

    validation_scores = {}

    for alpha in alphas:
        validation_scores[alpha] = []

    tuning_start_time = time.perf_counter()

    for i, (train_indices, validation_indices) in enumerate(cv_splits):
        print(f"\nFold {i + 1}/{len(cv_splits)}", flush=True)

        fold_train_df = train_df.iloc[train_indices]
        fold_validation_df = train_df.iloc[validation_indices]

        fold_data = prepare_dataset(
            fold_train_df,
            fold_validation_df,
            include_traffic=include_traffic
        )

        for alpha in alphas:
            start_time = time.perf_counter()

            if model_type == "ridge":
                _model, _y_pred, results = train_ridge_regression(fold_data, alpha)
            else:
                _model, _y_pred, results = train_lasso_regression(fold_data, alpha)

            elapsed_time = time.perf_counter() - start_time

            validation_scores[alpha].append(results["MSE"])

            print(f"Alpha: {alpha} | MSE: {results['MSE']:.6f} | Time: {elapsed_time:.2f}s", flush=True)

    average_scores = {}

    for alpha in alphas:
        average_scores[alpha] = np.mean(validation_scores[alpha])

    best_alpha = min(average_scores, key=average_scores.get)

    total_time = time.perf_counter() - tuning_start_time

    print(f"\nTotal tuning time: {total_time:.2f} seconds")

    return best_alpha, average_scores

def run_regression_experiments(train_df: pd.DataFrame, test_df: pd.DataFrame):
    experiment_results = []
    trained_models = {}
    predictions = {}
    tuning_results = {}

    # Current-speed baseline
    baseline_results = evaluate_speed_baseline(test_df)

    experiment_results.append({
        "Model": "Current-Speed Baseline",
        "Traffic Features": "N/A",
        "Alpha": None,
        "MSE": baseline_results["MSE"],
        "R2": baseline_results["R2"]
    })

    predictions["baseline"] = test_df["v_Vel"].to_numpy()

    # Evaluate both feature configurations
    for include_traffic in [False, True]:
        if include_traffic:
            configuration = "With Traffic"
        else:
            configuration = "Without Traffic"

        print(f"\nRunning regression experiments: {configuration}")

        data = prepare_dataset(
            train_df,
            test_df,
            include_traffic=include_traffic
        )

        # Linear Regression
        print("Training Linear Regression...")

        model, y_pred, results = train_linear_regression(data)

        experiment_results.append({
            "Model": "Linear Regression",
            "Traffic Features": configuration,
            "Alpha": None,
            "MSE": results["MSE"],
            "R2": results["R2"]
        })

        trained_models[f"linear_{configuration}"] = model
        predictions[f"linear_{configuration}"] = y_pred

        # Ridge Regression
        print("Tuning Ridge Regression...")

        best_alpha, average_scores = tune_regularization(
            train_df,
            model_type="ridge",
            include_traffic=include_traffic
        )

        tuning_results[f"ridge_{configuration}"] = average_scores

        print(f"Best Ridge alpha: {best_alpha}")
        print("Training Ridge Regression...")

        model, y_pred, results = train_ridge_regression(data, best_alpha)

        experiment_results.append({
            "Model": "Ridge Regression",
            "Traffic Features": configuration,
            "Alpha": best_alpha,
            "MSE": results["MSE"],
            "R2": results["R2"]
        })

        trained_models[f"ridge_{configuration}"] = model
        predictions[f"ridge_{configuration}"] = y_pred

        # Lasso Regression
        print("Tuning Lasso Regression...")

        best_alpha, average_scores = tune_regularization(
            train_df,
            model_type="lasso",
            include_traffic=include_traffic
        )

        tuning_results[f"lasso_{configuration}"] = average_scores

        print(f"Best Lasso alpha: {best_alpha}")
        print("Training Lasso Regression...")

        model, y_pred, results = train_lasso_regression(
            data, best_alpha
        )

        experiment_results.append({
            "Model": "Lasso Regression",
            "Traffic Features": configuration,
            "Alpha": best_alpha,
            "MSE": results["MSE"],
            "R2": results["R2"]
        })

        trained_models[f"lasso_{configuration}"] = model
        predictions[f"lasso_{configuration}"] = y_pred

    results_df = pd.DataFrame(experiment_results)

    return results_df, trained_models, predictions, tuning_results
