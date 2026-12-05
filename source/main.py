"""
Main entry point for running the Energy Efficiency ML pipeline.

"""

import warnings
from sklearn.exceptions import ConvergenceWarning
from optuna.exceptions import ExperimentalWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=ExperimentalWarning)

from config import data_path, columns, sqlite_url_cool, sqlite_url_heat, N_TRIALS
from data_loader import load_and_clean_data, prepare_data
from eda import run_feature_importance, run_eda
from tuning import run_optuna_tuning, visualize_optuna
from model import train_evaluate_and_save


def main():
    """
    Execute the full pipeline: data loading, EDA, hyperparameter tuning, training, and saving.
    """
    df = load_and_clean_data(data_path)

    X_importance = run_feature_importance(df)
    run_eda(df, X_importance, columns)

    (
        X, Y_Heating, Y_Cooling,
        x_train_heat, x_test_heat, y_train_heat, y_test_heat,
        x_train_cool, x_test_cool, y_train_cool, y_test_cool,
        preprocessor
    ) = prepare_data(df)

    study_heat, study_cool, best_params_heat, best_params_cool = run_optuna_tuning(
        preprocessor,
        x_train_heat, y_train_heat,
        x_train_cool, y_train_cool,
        sqlite_url_cool, sqlite_url_heat,
        N_TRIALS
    )

    visualize_optuna(study_heat, study_cool)

    train_evaluate_and_save(
        best_params_heat, best_params_cool, preprocessor,
        X, Y_Heating, Y_Cooling,
        x_train_heat, x_test_heat, y_train_heat, y_test_heat,
        x_train_cool, x_test_cool, y_train_cool, y_test_cool
    )


if __name__ == "__main__":
    main()
