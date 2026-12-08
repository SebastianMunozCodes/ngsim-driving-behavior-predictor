import time
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, f1_score, 
    confusion_matrix
)

from src.dataset_preparation import (
    prepare_dataset,
    create_cross_validation_splits,
    CLASSIFICATION_TARGET,
    RANDOM_STATE
)

LOGISTIC_C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]

TREE_MAX_DEPTHS = [3, 5, 10, 15, 20]

def evaluate_classification(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }

def evaluate_majority_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame):
    majority_class = train_df[CLASSIFICATION_TARGET].value_counts().idxmax()

    y_true = test_df[CLASSIFICATION_TARGET]

    y_pred = np.full(len(test_df), majority_class)

    results = evaluate_classification(y_true, y_pred)

    return y_pred, results

def train_logistic_regression(data: dict, C: float):
    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train_clf"]
    y_test = data["y_test_clf"]

    model = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = evaluate_classification(y_test, y_pred)

    return model, y_pred, results

def train_decision_tree(data: dict, max_depth: int):
    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train_clf"]
    y_test = data["y_test_clf"]

    model = DecisionTreeClassifier(criterion="gini", max_depth=max_depth, class_weight="balanced", random_state=RANDOM_STATE)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = evaluate_classification(y_test, y_pred)

    return model, y_pred, results

def tune_classification(train_df: pd.DataFrame, model_type: str, include_traffic: bool = True):
    if model_type == "logistic":
        parameters = LOGISTIC_C_VALUES
    elif model_type == "tree":
        parameters = TREE_MAX_DEPTHS
    else:
        raise ValueError("Invalid model type.")

    cv_splits = create_cross_validation_splits(train_df)

    validation_scores = {}

    for parameter in parameters:
        validation_scores[parameter] = []

    tuning_start_time = time.perf_counter()

    for i, (train_indices, validation_indices) in enumerate(cv_splits):
        print(f"\nFold {i + 1}/{len(cv_splits)}", flush=True)

        fold_train_df = train_df.iloc[train_indices]
        fold_validation_df = train_df.iloc[validation_indices]

        fold_data = prepare_dataset(fold_train_df, fold_validation_df, include_traffic=include_traffic)

        for parameter in parameters:
            start_time = time.perf_counter()

            if model_type == "logistic":
                _model, _y_pred, results = train_logistic_regression(fold_data, parameter)
            else:
                _model, _y_pred, results = train_decision_tree(fold_data, parameter)

            elapsed_time = time.perf_counter() - start_time

            validation_scores[parameter].append(results["F1"])

            print(f"Parameter: {parameter} | F1: {results['F1']:.6f} | Time: {elapsed_time:.2f}s", flush=True)

    average_scores = {}

    for parameter in parameters:
        average_scores[parameter] = np.mean(validation_scores[parameter])

    best_parameter = max(average_scores, key=average_scores.get)

    total_time = time.perf_counter() - tuning_start_time

    print(f"\nTotal tuning time: {total_time:.2f} seconds")

    return best_parameter, average_scores

def run_classification_experiments(train_df: pd.DataFrame, test_df: pd.DataFrame):
    experiment_results = []
    trained_models = {}
    predictions = {}
    tuning_results = {}

    # Majority-class baseline
    y_pred, baseline_results = evaluate_majority_baseline(train_df, test_df)

    experiment_results.append({
        "Model": "Majority-Class Baseline",
        "Traffic Features": "N/A",
        "Hyperparameter": None,
        "Value": None,
        "Accuracy": baseline_results["Accuracy"],
        "Precision": baseline_results["Precision"],
        "Recall": baseline_results["Recall"],
        "F1": baseline_results["F1"]
    })

    predictions["baseline"] = y_pred

    # Evaluate both feature configurations
    for include_traffic in [False, True]:
        if include_traffic:
            configuration = "With Traffic"
        else:
            configuration = "Without Traffic"

        print(f"\nRunning classification experiments: {configuration}")

        data = prepare_dataset(train_df, test_df, include_traffic=include_traffic)

        # Logistic Regression
        print("Tuning Logistic Regression...")

        best_C, average_scores = tune_classification(train_df, model_type="logistic", include_traffic=include_traffic)

        tuning_results[f"logistic_{configuration}"] = average_scores

        print(f"Best Logistic Regression C: {best_C}")
        print("Training Logistic Regression...")

        model, y_pred, results = train_logistic_regression(data, best_C)

        experiment_results.append({
            "Model": "Logistic Regression",
            "Traffic Features": configuration,
            "Hyperparameter": "C",
            "Value": best_C,
            "Accuracy": results["Accuracy"],
            "Precision": results["Precision"],
            "Recall": results["Recall"],
            "F1": results["F1"]
        })

        trained_models[f"logistic_{configuration}"] = model
        predictions[f"logistic_{configuration}"] = y_pred

        # Decision Tree
        print("Tuning Decision Tree...")

        best_depth, average_scores = tune_classification(train_df, model_type="tree", include_traffic=include_traffic)

        tuning_results[f"tree_{configuration}"] = average_scores

        print(f"Best Decision Tree max_depth: {best_depth}")
        print("Training Decision Tree...")

        model, y_pred, results = train_decision_tree(data, best_depth)

        experiment_results.append({
            "Model": "Decision Tree",
            "Traffic Features": configuration,
            "Hyperparameter": "max_depth",
            "Value": best_depth,
            "Accuracy": results["Accuracy"],
            "Precision": results["Precision"],
            "Recall": results["Recall"],
            "F1": results["F1"]
        })

        trained_models[f"tree_{configuration}"] = model
        predictions[f"tree_{configuration}"] = y_pred

    results_df = pd.DataFrame(experiment_results)

    return results_df, trained_models, predictions, tuning_results
