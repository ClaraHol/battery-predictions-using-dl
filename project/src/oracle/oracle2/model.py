from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .config import HyperParameters, OracleConfig
from .data import ConditionCluster, copy_clusters, feature_columns


@dataclass
class OracleModel:
    hyperparameters: HyperParameters
    feature_columns: list[str]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    coordinate_scaler: StandardScaler
    parameter_scaler: StandardScaler
    meta_predictor: MultiOutputRegressor
    training_coordinates: np.ndarray
    training_parameters: np.ndarray


def _stack_feature_matrix(clusters: Sequence[ConditionCluster], features: Sequence[str]) -> np.ndarray:
    if not clusters:
        return np.empty((0, len(features)), dtype=float)
    return np.vstack([c.rows[list(features)].to_numpy(dtype=float) for c in clusters])


def standardize_cluster_pair(
    train_clusters: Sequence[ConditionCluster],
    test_clusters: Sequence[ConditionCluster],
    config: OracleConfig,
) -> tuple[list[ConditionCluster], list[ConditionCluster], np.ndarray, np.ndarray]:
    train = copy_clusters(train_clusters)
    test = copy_clusters(test_clusters)
    if not train:
        raise ValueError("No training condition clusters")

    features = feature_columns(train[0].rows)
    train_matrix = _stack_feature_matrix(train, features)
    if config.normalization_mode == "paper":
        test_matrix = _stack_feature_matrix(test, features)
        matrix = np.vstack([train_matrix, test_matrix]) if len(test_matrix) else train_matrix
    else:
        matrix = train_matrix

    mean = np.mean(matrix, axis=0)
    std = np.std(matrix, axis=0, ddof=1)
    if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(std)) or np.any(std <= 0):
        bad = [features[i] for i in np.where((~np.isfinite(std)) | (std <= 0))[0]]
        raise ValueError(f"Invalid feature standard deviation for {bad}")

    for clusters in (train, test):
        for cluster in clusters:
            x = cluster.rows[features].to_numpy(dtype=float)
            cluster.rows.loc[:, features] = (x - mean) / std

    return train, test, mean, std


def drop_small_training_clusters(
    clusters: Sequence[ConditionCluster], config: OracleConfig
) -> list[ConditionCluster]:
    return [c for c in clusters if len(c.rows) >= config.min_training_cluster_size]


def _paper_zero_underidentified_features(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Reproduce the released per-cluster feature-zeroing rule.

    The source computes mutual-information scores for all 28 columns then zeros
    every feature ranked from (n_cells - 1) onward.  This effectively limits a
    cluster with n cells to at most n-1 active predictors.
    """
    x = np.asarray(x, dtype=float).copy()
    n_features = x.shape[1]
    k_value = 10 if n_features > 10 else 5 if n_features > 6 else 3 if n_features > 3 else 1
    selector = SelectKBest(score_func=mutual_info_regression, k=min(k_value, n_features))
    selector.fit(x, y)
    scores = np.asarray(selector.scores_, dtype=float)
    scores = np.nan_to_num(scores, nan=-np.inf)
    zero_idx = np.argsort(-scores)[x.shape[0] - 1 :]
    if len(zero_idx):
        x[:, zero_idx] = 0.0
    return x


def _fit_cluster_parameters(
    train_clusters: Sequence[ConditionCluster],
    hp: HyperParameters,
    features: Sequence[str],
    target_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = []
    parameters = []

    for cluster in train_clusters:
        x = cluster.rows[list(features)].to_numpy(dtype=float)
        y = cluster.rows[target_col].to_numpy(dtype=float)
        x = _paper_zero_underidentified_features(x, y)

        base = linear_model.ElasticNet(
            alpha=hp.alpha_f_sbi,
            random_state=0,
            l1_ratio=hp.l1_ratio,
        )
        base.fit(x, y)
        parameters.append(np.insert(base.coef_, 0, base.intercept_))
        coordinates.append(cluster.coordinate)

    if not parameters:
        raise ValueError("No training clusters remain after minimum-size filtering")
    return np.asarray(coordinates, dtype=float), np.asarray(parameters, dtype=float)


def fit_oracle(
    train_clusters: Sequence[ConditionCluster],
    hp: HyperParameters,
    config: OracleConfig,
    *,
    target_col: str = "cycle_life_efc",
    feature_mean: np.ndarray | None = None,
    feature_std: np.ndarray | None = None,
) -> OracleModel:
    if not train_clusters:
        raise ValueError("No training clusters supplied")
    features = feature_columns(train_clusters[0].rows)
    train_clusters = drop_small_training_clusters(train_clusters, config)

    coordinates, parameters = _fit_cluster_parameters(
        train_clusters, hp, features, target_col
    )

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train = scaler_x.fit_transform(coordinates)
    y_train = scaler_y.fit_transform(parameters)

    svr = SVR(kernel="rbf", C=hp.C_f_ope, epsilon=hp.epsilon_f_ope)
    meta = MultiOutputRegressor(svr)
    meta.fit(x_train, y_train)

    if feature_mean is None:
        feature_mean = np.zeros(len(features), dtype=float)
    if feature_std is None:
        feature_std = np.ones(len(features), dtype=float)

    return OracleModel(
        hyperparameters=hp,
        feature_columns=list(features),
        feature_mean=np.asarray(feature_mean),
        feature_std=np.asarray(feature_std),
        coordinate_scaler=scaler_x,
        parameter_scaler=scaler_y,
        meta_predictor=meta,
        training_coordinates=coordinates,
        training_parameters=parameters,
    )


def predict_oracle(
    model: OracleModel,
    test_clusters: Sequence[ConditionCluster],
    *,
    target_col: str = "cycle_life_efc",
) -> pd.DataFrame:
    if not test_clusters:
        return pd.DataFrame(
            columns=["cell_id", "true_efc", "predicted_efc", "evaluation_group", "condition_cluster"]
        )

    coords = np.asarray([c.coordinate for c in test_clusters], dtype=float)
    x = model.coordinate_scaler.transform(coords)
    pred_scaled = model.meta_predictor.predict(x)
    parameters = model.parameter_scaler.inverse_transform(pred_scaled)

    records = []
    for cluster, coeff in zip(test_clusters, parameters):
        x_cell = cluster.rows[model.feature_columns].to_numpy(dtype=float)
        pred = np.abs(coeff[0] + x_cell @ coeff[1:])
        true = cluster.rows[target_col].to_numpy(dtype=float)
        group = cluster.rows["evaluation_group"].astype(str).to_numpy()
        cell_ids = cluster.rows["cell_id"].astype(str).to_numpy()
        coord_label = f"T={cluster.coordinate[0]:g}|Cc={cluster.coordinate[1]:g}|Cd={cluster.coordinate[2]:g}"
        for cid, yt, yp, gid in zip(cell_ids, true, pred, group):
            records.append(
                {
                    "cell_id": cid,
                    "true_efc": float(yt),
                    "predicted_efc": float(yp),
                    "evaluation_group": gid,
                    "condition_cluster": coord_label,
                    "temperature_C": float(cluster.coordinate[0]),
                    "charge_c_rate": float(cluster.coordinate[1]),
                    "discharge_c_rate": float(cluster.coordinate[2]),
                }
            )
    return pd.DataFrame.from_records(records)


def evaluate_predictions(predictions: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    if predictions.empty:
        raise ValueError("No predictions to evaluate")

    true = predictions["true_efc"].to_numpy(dtype=float)
    pred = predictions["predicted_efc"].to_numpy(dtype=float)
    ape = np.abs(true - pred) / true
    cell_mape = float(np.mean(ape))

    groups = (
        predictions.groupby("evaluation_group", sort=True)
        .agg(true_efc=("true_efc", "mean"), predicted_efc=("predicted_efc", "mean"), n_cells=("cell_id", "size"))
        .reset_index()
    )
    groups["absolute_percentage_error"] = (
        np.abs(groups["true_efc"] - groups["predicted_efc"]) / groups["true_efc"]
    )
    group_mape = float(groups["absolute_percentage_error"].mean())

    metrics = {
        "n_cells": int(len(predictions)),
        "n_evaluation_groups": int(len(groups)),
        "n_condition_clusters": int(predictions["condition_cluster"].nunique()),
        "cell_mape": cell_mape,
        "group_mape": group_mape,
    }
    return metrics, groups
