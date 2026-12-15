#!/usr/bin/env python3
"""
Compare two Oracle hyperparameter configurations using the released
Case 1 public-data 5-fold CV objective.

Run from the reproduction directory:

    cd src/reproduction
    python3 compare_public_cv_configs.py

This script does not modify the released paper code.
"""

import sys

import numpy as np
import optuna
import pandas as pd
import sklearn
import matplotlib
import openpyxl

import case1_main
from case1_data_preparation import generate_data_list_group_mape


CONFIGS = {
    "paper_reported": {
        "alpha_f_sbi": 0.8,
        "C_f_ope": 1.4,
        "epsilon_f_ope": 0.2,
        "l1_ratio": 0.8,
    },
    "previous_new_env_cv_best": {
        "alpha_f_sbi": 1.1,
        "C_f_ope": 0.9,
        "epsilon_f_ope": 0.1,
        "l1_ratio": 0.4,
    },
}


def print_environment():
    print("=== Environment ===")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"numpy        : {np.__version__}")
    print(f"optuna       : {optuna.__version__}")
    print(f"pandas       : {pd.__version__}")
    print(f"scikit-learn : {sklearn.__version__}")
    print(f"matplotlib   : {matplotlib.__version__}")
    print(f"openpyxl     : {openpyxl.__version__}")
    print()


def evaluate_config(name, params, train_feat_0, train_label_0, train_feat_50, train_label_50):
    trial = optuna.trial.FixedTrial(params)

    objective = case1_main.objective_linear_k_fold(
        trial,
        train_feat_0,
        train_label_0,
        train_feat_50,
        train_label_50,
    )
    cv_mape = -float(objective)

    print(name)
    print(
        "  params: "
        f"alpha_f_sbi={params['alpha_f_sbi']}, "
        f"C_f_ope={params['C_f_ope']}, "
        f"epsilon_f_ope={params['epsilon_f_ope']}, "
        f"l1_ratio={params['l1_ratio']}"
    )
    print(f"  public 5-fold CV MAPE = {cv_mape:.12f} ({100 * cv_mape:.4f}%)")
    print()

    return cv_mape


def main():
    print_environment()

    print("Loading the same public training arrays used by case1_main.py ...")
    _, _, _, _, train_feat_0, train_label_0 = generate_data_list_group_mape(0)
    _, _, _, _, train_feat_50, train_label_50 = generate_data_list_group_mape(50)

    print(f"EFC0 tuning cells : {train_feat_0.shape[0]}")
    print(f"EFC50 tuning cells: {train_feat_50.shape[0]}")
    print()

    results = {}
    for name, params in CONFIGS.items():
        results[name] = evaluate_config(
            name,
            params,
            train_feat_0,
            train_label_0,
            train_feat_50,
            train_label_50,
        )

    paper = results["paper_reported"]
    previous_best = results["previous_new_env_cv_best"]

    print("=== Comparison ===")
    print(f"paper_reported MAPE          : {paper:.12f}")
    print(f"previous_new_env_cv_best MAPE: {previous_best:.12f}")
    print(f"difference (paper - previous): {paper - previous_best:+.12f}")

    if paper < previous_best:
        print("Result: the paper-reported parameters are preferred in this environment.")
    elif previous_best < paper:
        print("Result: the previously found new-environment parameters are preferred.")
    else:
        print("Result: the two configurations tie.")


if __name__ == "__main__":
    main()
