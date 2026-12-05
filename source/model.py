"""
Model building, training, evaluation, cross-validation, and serialization module.

"""

import numpy as np
import joblib
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold


def train_evaluate_and_save(best_params_heat, best_params_cool, preprocessor,
                            X, Y_Heating, Y_Cooling,
                            x_train_heat, x_test_heat, y_train_heat, y_test_heat,
                            x_train_cool, x_test_cool, y_train_cool, y_test_cool):
    """Build final SVR pipelines, evaluate on test and CV splits, refit on full data, and save models.

    Args:
        best_params_heat (dict): Best hyperparameters found by Optuna for heating load.
        best_params_cool (dict): Best hyperparameters found by Optuna for cooling load.
        preprocessor (ColumnTransformer): Feature preprocessing pipeline.
        X (pd.DataFrame): Full feature matrix for final model refitting.
        Y_Heating (pd.Series): Full heating load target series.
        Y_Cooling (pd.Series): Full cooling load target series.
        x_train_heat (pd.DataFrame): Training features for heating load.
        x_test_heat (pd.DataFrame): Test features for heating load.
        y_train_heat (pd.Series): Training target for heating load.
        y_test_heat (pd.Series): Test target for heating load.
        x_train_cool (pd.DataFrame): Training features for cooling load.
        x_test_cool (pd.DataFrame): Test features for cooling load.
        y_train_cool (pd.Series): Training target for cooling load.
        y_test_cool (pd.Series): Test target for cooling load.
    """
    # 1- Build final SVR parameters

    k = best_params_heat["kernel"]
    params_heat = {
        "kernel": k,
        "epsilon": best_params_heat["epsilon"],
        "shrinking": best_params_heat["shrinking"],
        "tol": 1e-3,
        "cache_size": 500,
        "max_iter": 100000,
        "C": best_params_heat["C_" + k],
    }
    if k in ["rbf", "poly"]:
        params_heat["gamma"] = best_params_heat["gamma_" + k]
    if k == "poly":
        params_heat["degree"] = best_params_heat["degree"]
        params_heat["coef0"] = best_params_heat["coef0"]

    k = best_params_cool["kernel"]
    params_cool = {
        "kernel": k,
        "epsilon": best_params_cool["epsilon"],
        "shrinking": best_params_cool["shrinking"],
        "tol": 1e-3,
        "cache_size": 500,
        "max_iter": 100000,
        "C": best_params_cool["C_" + k],
    }
    if k in ["rbf", "poly"]:
        params_cool["gamma"] = best_params_cool["gamma_" + k]
    if k == "poly":
        params_cool["degree"] = best_params_cool["degree"]
        params_cool["coef0"] = best_params_cool["coef0"]

    # 2 - Final models

    model_heat = TransformedTargetRegressor(
        regressor=Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', SVR(**params_heat)),
        ]),
        transformer=StandardScaler()
    )

    model_cool = TransformedTargetRegressor(
        regressor=Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', SVR(**params_cool)),
        ]),
        transformer=StandardScaler()
    )

    # 3 - Model training and prediction

    model_heat.fit(x_train_heat, y_train_heat)
    model_cool.fit(x_train_cool, y_train_cool)
    y_hat_heat = model_heat.predict(x_test_heat)
    y_hat_cold = model_cool.predict(x_test_cool)

    # 4 - Model evaluation

    MAE_cold = mean_absolute_error(y_test_cool, y_hat_cold)
    MSE_cold = mean_squared_error(y_test_cool, y_hat_cold)
    RMSE_cold = np.sqrt(MSE_cold)

    MAE_heat = mean_absolute_error(y_test_heat, y_hat_heat)
    MSE_heat = mean_squared_error(y_test_heat, y_hat_heat)
    RMSE_heat = np.sqrt(MSE_heat)

    print("Cooling model evaluation")
    print(MAE_cold)
    print(MSE_cold)
    print(RMSE_cold)
    print(f"Base on RMSE : {(RMSE_cold / y_test_cool.mean()) * 100:.2f}%")

    print("Heating model evaluation")
    print(MAE_heat)
    print(MSE_heat)
    print(RMSE_heat)
    print(f" Base on RMSE{(RMSE_heat / y_test_heat.mean()) * 100:.2f}%")

    # 5 - Cross validation

    kfold = KFold(shuffle=True, random_state=42, n_splits=6)
    cros_val_cool = np.sqrt(-cross_val_score(model_cool, x_train_cool, y_train_cool, cv=kfold,
                                             scoring='neg_mean_squared_error')).mean()
    cros_val_heat = np.sqrt(-cross_val_score(model_heat, x_train_heat, y_train_heat, cv=kfold,
                                             scoring='neg_mean_squared_error')).mean()

    print("Cooling cross validation RMSE")
    print(cros_val_cool)
    print("Heating cross validation RMSE")
    print(cros_val_heat)

    # 6 - Clone and fit final models

    print("Final model training")
    print("Saving models in artifact/models")

    final_model_heat = clone(model_heat)
    final_model_cool = clone(model_cool)

    final_model_cool.fit(X, Y_Cooling)
    final_model_heat.fit(X, Y_Heating)

    # 7 - Save models

    joblib.dump(final_model_heat, '../artifact/models/SVR_Heating.joblib')
    joblib.dump(final_model_cool, '../artifact/models/SVR_Cooling.joblib')
