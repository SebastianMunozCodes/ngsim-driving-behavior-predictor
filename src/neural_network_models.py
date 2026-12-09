import time

import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.dataset_preparation import prepare_dataset, RANDOM_STATE
from src.regression_models import evaluate_regression
from src.classification_models import evaluate_classification

VALIDATION_SIZE = 0.20

HIDDEN_LAYERS = [64, 32]
LEARNING_RATE = 0.001
BATCH_SIZE = 256
MAX_EPOCHS = 50
PATIENCE = 5

CLASSIFICATION_THRESHOLD = 0.5

def split_validation_dataset(train_df: pd.DataFrame):
    vehicle_ids = train_df["Vehicle_ID"].unique()

    training_vehicle_ids, validation_vehicle_ids = train_test_split(vehicle_ids, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE)

    training_df = train_df[train_df["Vehicle_ID"].isin(training_vehicle_ids)].copy()
    validation_df = train_df[train_df["Vehicle_ID"].isin(validation_vehicle_ids)].copy()

    return training_df, validation_df

def build_regression_model(input_dim: int):
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(HIDDEN_LAYERS[0], activation="relu"),
        tf.keras.layers.Dense(HIDDEN_LAYERS[1], activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss="mse", metrics=["mae"])

    return model

def build_classification_model(input_dim: int):
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(HIDDEN_LAYERS[0], activation="relu"),
        tf.keras.layers.Dense(HIDDEN_LAYERS[1], activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss="binary_crossentropy", metrics=["accuracy"])

    return model

def calculate_class_weights(y_train):
    classes = np.unique(y_train)

    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)

    return {int(label): float(weight) for label, weight in zip(classes, weights)}

def create_early_stopping():
    return tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)

def standardize_regression_targets(y_train, y_validation):
    scaler = StandardScaler()

    y_train_scaled = scaler.fit_transform(np.asarray(y_train).reshape(-1, 1)).astype(np.float32)
    y_validation_scaled = scaler.transform(np.asarray(y_validation).reshape(-1, 1)).astype(np.float32)

    return y_train_scaled, y_validation_scaled, scaler

def train_neural_network_regression(data: dict):
    X_train = data["X_train"].to_numpy(dtype=np.float32)
    X_validation = data["X_test"].to_numpy(dtype=np.float32)

    y_train = data["y_train_reg"]
    y_validation = data["y_test_reg"]

    y_train_scaled, y_validation_scaled, target_scaler = standardize_regression_targets(y_train, y_validation)

    model = build_regression_model(X_train.shape[1])

    start_time = time.perf_counter()

    history = model.fit(
        X_train,
        y_train_scaled,
        validation_data=(X_validation, y_validation_scaled),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[create_early_stopping()],
        verbose=2
    )

    training_time = time.perf_counter() - start_time

    predictions_scaled = model.predict(X_validation, batch_size=BATCH_SIZE, verbose=0)

    predictions = target_scaler.inverse_transform(predictions_scaled).flatten()

    results = evaluate_regression(y_validation, predictions)

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    return model, predictions, results, history.history, target_scaler, best_epoch, training_time

def train_neural_network_classification(data: dict):
    X_train = data["X_train"].to_numpy(dtype=np.float32)
    X_validation = data["X_test"].to_numpy(dtype=np.float32)

    y_train = data["y_train_clf"].to_numpy(dtype=np.float32)
    y_validation = data["y_test_clf"].to_numpy(dtype=np.float32)

    class_weights = calculate_class_weights(y_train)

    model = build_classification_model(X_train.shape[1])

    start_time = time.perf_counter()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[create_early_stopping()],
        verbose=2
    )

    training_time = time.perf_counter() - start_time

    probabilities = model.predict(X_validation, batch_size=BATCH_SIZE, verbose=0).flatten()

    predictions = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)

    results = evaluate_classification(y_validation, predictions)

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    return model, predictions, probabilities, results, history.history, best_epoch, training_time

def retrain_neural_network_regression(data: dict, best_epoch: int):
    X_train = data["X_train"].to_numpy(dtype=np.float32)
    X_test = data["X_test"].to_numpy(dtype=np.float32)

    y_train = data["y_train_reg"]
    y_test = data["y_test_reg"]

    target_scaler = StandardScaler()

    y_train_scaled = target_scaler.fit_transform(np.asarray(y_train).reshape(-1, 1)).astype(np.float32)

    model = build_regression_model(X_train.shape[1])

    start_time = time.perf_counter()

    model.fit(X_train, y_train_scaled, epochs=best_epoch, batch_size=BATCH_SIZE, verbose=2)

    training_time = time.perf_counter() - start_time

    predictions_scaled = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)

    predictions = target_scaler.inverse_transform(predictions_scaled).flatten()

    results = evaluate_regression(y_test, predictions)

    return model, predictions, results, target_scaler, training_time

def retrain_neural_network_classification(data: dict, best_epoch: int):
    X_train = data["X_train"].to_numpy(dtype=np.float32)
    X_test = data["X_test"].to_numpy(dtype=np.float32)

    y_train = data["y_train_clf"].to_numpy(dtype=np.float32)
    y_test = data["y_test_clf"].to_numpy(dtype=np.float32)

    class_weights = calculate_class_weights(y_train)

    model = build_classification_model(X_train.shape[1])

    start_time = time.perf_counter()

    model.fit(X_train, y_train, epochs=best_epoch, batch_size=BATCH_SIZE, class_weight=class_weights, verbose=2)

    training_time = time.perf_counter() - start_time

    probabilities = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0).flatten()

    predictions = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)

    results = evaluate_classification(y_test, predictions)

    return model, predictions, probabilities, results, training_time

def run_neural_network_experiments(train_df: pd.DataFrame, test_df: pd.DataFrame):
    start_time = time.perf_counter()

    regression_records = []
    classification_records = []

    trained_models = {}
    predictions = {}
    classification_probabilities = {}
    training_histories = {}
    validation_records = []
    target_scalers = {}
    preprocessing_objects = {}

    training_df, validation_df = split_validation_dataset(train_df)

    print("\nNeural Network Validation Split:")
    print("Training observations:", len(training_df))
    print("Validation observations:", len(validation_df))
    print("Training vehicles:", training_df["Vehicle_ID"].nunique())
    print("Validation vehicles:", validation_df["Vehicle_ID"].nunique())

    configurations = [
        ("Without Traffic", False),
        ("With Traffic", True)
    ]

    for configuration, include_traffic in configurations:
        print("\n" + "=" * 80)
        print(f"NEURAL NETWORK EXPERIMENTS: {configuration.upper()}")
        print("=" * 80)

        validation_data = prepare_dataset(training_df, validation_df, include_traffic=include_traffic)

        final_data = prepare_dataset(train_df, test_df, include_traffic=include_traffic)

        preprocessing_objects[configuration] = {
            "encoder": final_data["encoder"],
            "scaler": final_data["scaler"]
        }

        # Regression validation
        print(f"\nTraining Regression Neural Network — {configuration}")

        _model, _predictions, validation_results, history, _target_scaler, best_epoch, validation_time = train_neural_network_regression(validation_data)

        regression_key = f"neural_regression_{configuration}"

        training_histories[regression_key] = history

        validation_records.append({
            "Model": "Neural Network Regression",
            "Traffic Features": configuration,
            "Best Epoch": best_epoch,
            "Completed Epochs": len(history["loss"]),
            "Validation MSE": validation_results["MSE"],
            "Validation R2": validation_results["R2"],
            "Training Time": validation_time
        })

        print(f"\nBest Regression Epoch: {best_epoch}")
        print(f"Validation MSE: {validation_results['MSE']:.6f}")

        # Final regression model
        print("\nRetraining Regression Neural Network...")

        model, y_pred, results, target_scaler, training_time = retrain_neural_network_regression(final_data, best_epoch)

        trained_models[regression_key] = model
        predictions[regression_key] = y_pred
        target_scalers[regression_key] = target_scaler

        regression_records.append({
            "Model": "Neural Network",
            "Traffic Features": configuration,
            "Best Epoch": best_epoch,
            "Training Time": training_time,
            **results
        })

        # Classification validation
        print(f"\nTraining Classification Neural Network — {configuration}")

        _model, _predictions, _probabilities, validation_results, history, best_epoch, validation_time = train_neural_network_classification(validation_data)

        classification_key = f"neural_classification_{configuration}"

        training_histories[classification_key] = history

        validation_records.append({
            "Model": "Neural Network Classification",
            "Traffic Features": configuration,
            "Best Epoch": best_epoch,
            "Completed Epochs": len(history["loss"]),
            "Validation Accuracy": validation_results["Accuracy"],
            "Validation Precision": validation_results["Precision"],
            "Validation Recall": validation_results["Recall"],
            "Validation F1": validation_results["F1"],
            "Training Time": validation_time
        })

        print(f"\nBest Classification Epoch: {best_epoch}")
        print(f"Validation F1: {validation_results['F1']:.6f}")

        # Final classification model
        print("\nRetraining Classification Neural Network...")

        model, y_pred, probabilities, results, training_time = retrain_neural_network_classification(final_data, best_epoch)

        trained_models[classification_key] = model
        predictions[classification_key] = y_pred
        classification_probabilities[classification_key] = probabilities

        classification_records.append({
            "Model": "Neural Network",
            "Traffic Features": configuration,
            "Best Epoch": best_epoch,
            "Threshold": CLASSIFICATION_THRESHOLD,
            "Training Time": training_time,
            **results
        })

    regression_results = pd.DataFrame(regression_records)
    classification_results = pd.DataFrame(classification_records)
    validation_results = pd.DataFrame(validation_records)

    total_time = time.perf_counter() - start_time

    print(f"\nTotal Neural Network Experiment Time: {total_time:.2f} seconds")

    return {
        "regression_results": regression_results,
        "classification_results": classification_results,
        "validation_results": validation_results,
        "trained_models": trained_models,
        "predictions": predictions,
        "classification_probabilities": classification_probabilities,
        "training_histories": training_histories,
        "target_scalers": target_scalers,
        "preprocessing_objects": preprocessing_objects,
        "total_time": total_time
    }

