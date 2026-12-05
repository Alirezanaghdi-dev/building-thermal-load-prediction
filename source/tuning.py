"""
Hyperparameter tuning and Optuna visualization module for SVR models.
"""

import numpy as np
from matplotlib import pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold
import optuna
import optuna.visualization.matplotlib as vis
from optuna.importance import FanovaImportanceEvaluator


def run_optuna_tuning(preprocessor, x_train_heat, y_train_heat, x_train_cool, y_train_cool,
                      sqlite_url_cool, sqlite_url_heat, N_TRIALS):
    """
    Run Optuna hyperparameter optimization for both heating and cooling SVR models.

    Args:
        preprocessor (ColumnTransformer): Feature preprocessing pipeline.
        x_train_heat (pd.DataFrame): Training features for heating load.
        y_train_heat (pd.Series): Training target for heating load.
        x_train_cool (pd.DataFrame): Training features for cooling load.
        y_train_cool (pd.Series): Training target for cooling load.
        sqlite_url_cool (str): SQLite storage URL for cooling Optuna study.
        sqlite_url_heat (str): SQLite storage URL for heating Optuna study.
        N_TRIALS (int): Total number of completed trials to run per study.

    Returns:
        tuple: (study_heat, study_cool, best_params_heat, best_params_cool).
    """
    # 1 - Optuna objective functions

    def svr_heat_objecctive(trial):
        """Optuna objective function for minimizing heating load RMSE via 5-fold CV."""
        kernel = trial.suggest_categorical('kernel', ['linear', 'rbf', 'poly'])

        params = {
            "kernel": kernel,
            "epsilon": trial.suggest_float("epsilon", 0.001, 2, log=True),
            "shrinking": trial.suggest_categorical("shrinking", [True, False]),
            "tol": 1e-3,
            "cache_size": 500,
            "max_iter": 100000
        }
        if params["kernel"] == "linear":
            params["C"] = trial.suggest_float("C_linear", 0.01, 100, log=True)

        elif params["kernel"] == "rbf":
            params["C"] = trial.suggest_float("C_rbf", 0.01, 1000, log=True)
            params["gamma"] = trial.suggest_float("gamma_rbf", 1e-4, 10, log=True)

        elif params["kernel"] == "poly":
            params["C"] = trial.suggest_float("C_poly", 0.01, 100, log=True)
            params["gamma"] = trial.suggest_float("gamma_poly", 1e-4, 1, log=True)
            params["degree"] = trial.suggest_int("degree", 2, 4)
            params["coef0"] = trial.suggest_float("coef0", 0, 2)

        model = TransformedTargetRegressor(
            regressor=Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('model', SVR(**params))
            ]),
            transformer=StandardScaler()
        )
        k_fold = KFold(n_splits=5, shuffle=True, random_state=42)
        cros_val = np.sqrt(-cross_val_score(model, x_train_heat, y_train_heat, cv=k_fold, scoring='neg_mean_squared_error').mean())

        return cros_val

    def svr_cool_objecctive(trial):
        """Optuna objective function for minimizing cooling load RMSE via 5-fold CV."""
        kernel = trial.suggest_categorical('kernel', ['linear', 'rbf', 'poly'])

        params = {
            "kernel": kernel,
            "epsilon": trial.suggest_float("epsilon", 0.001, 2, log=True),
            "shrinking": trial.suggest_categorical("shrinking", [True, False]),
            "tol": 1e-3,
            "cache_size": 500,
            "max_iter": 100000
        }
        if params["kernel"] == "linear":
            params["C"] = trial.suggest_float("C_linear", 0.01, 100, log=True)

        elif params["kernel"] == "rbf":
            params["C"] = trial.suggest_float("C_rbf", 0.01, 1000, log=True)
            params["gamma"] = trial.suggest_float("gamma_rbf", 1e-4, 10, log=True)

        elif params["kernel"] == "poly":
            params["C"] = trial.suggest_float("C_poly", 0.01, 100, log=True)
            params["gamma"] = trial.suggest_float("gamma_poly", 1e-4, 1, log=True)
            params["degree"] = trial.suggest_int("degree", 2, 4)
            params["coef0"] = trial.suggest_float("coef0", 0, 2)

        model = TransformedTargetRegressor(
            regressor=Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('model', SVR(**params))
            ]),
            transformer=StandardScaler()
        )
        k_fold = KFold(n_splits=5, shuffle=True, random_state=42)
        cros_val = np.sqrt(-cross_val_score(model, x_train_cool, y_train_cool, cv=k_fold, scoring='neg_mean_squared_error').mean())

        return cros_val

    # 2 - Optuna study

    study_cool = optuna.create_study(study_name="SVR_Cooling",
                                     direction="minimize",
                                     storage=sqlite_url_cool,
                                     load_if_exists=True,
                                     sampler=optuna.samplers.TPESampler(seed=42))
    study_heat = optuna.create_study(study_name="SVR_Heating",
                                     direction="minimize",
                                     storage=sqlite_url_heat,
                                     load_if_exists=True,
                                     sampler=optuna.samplers.TPESampler(seed=42))

    done_cool = len([t for t in study_cool.trials if t.state == optuna.trial.TrialState.COMPLETE])
    done_heat = len([t for t in study_heat.trials if t.state == optuna.trial.TrialState.COMPLETE])

    print("Cooling optimization")
    if done_cool < N_TRIALS:
        study_cool.optimize(svr_cool_objecctive, n_trials=N_TRIALS - done_cool)
    else:
        print("already finished, loading from database")

    print("Heating optimization")
    if done_heat < N_TRIALS:
        study_heat.optimize(svr_heat_objecctive, n_trials=N_TRIALS - done_heat)
    else:
        print("already finished, loading from database")

    print("Best cooling parameters")
    best_params_cool = study_cool.best_params
    print(best_params_cool)
    print("Best heating parameters")
    best_params_heat = study_heat.best_params
    print(best_params_heat)

    return study_heat, study_cool, best_params_heat, best_params_cool


def visualize_optuna(study_heat, study_cool):
    """Plot and save optimization history and hyperparameter importance charts for both studies.

    Args:
        study_heat (optuna.study.Study): Completed Optuna study for heating load.
        study_cool (optuna.study.Study): Completed Optuna study for cooling load.
    """
    # -  visualize optuna

    # Optimization history
    vis.plot_optimization_history(study_heat)
    plt.gcf().suptitle("Heating Load")
    plt.tight_layout()
    plt.savefig("../artifact/plots/optimization_history_heat.png", dpi=300, bbox_inches="tight")
    plt.show()

    vis.plot_optimization_history(study_cool)
    plt.gcf().suptitle("Cooling Load")
    plt.tight_layout()
    plt.savefig("../artifact/plots/optimization_history_cool.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Parameter importances
    vis.plot_param_importances(study_heat, evaluator=FanovaImportanceEvaluator())
    plt.gcf().suptitle("Heating Load")
    plt.tight_layout()
    plt.savefig("../artifact/plots/param_importances_heat.png", dpi=300, bbox_inches="tight")
    plt.show()

    vis.plot_param_importances(study_cool, evaluator=FanovaImportanceEvaluator())
    plt.gcf().suptitle("Cooling Load")
    plt.tight_layout()
    plt.savefig("../artifact/plots/param_importances_cool.png", dpi=300, bbox_inches="tight")
    plt.show()
