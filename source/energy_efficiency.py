
from random import shuffle
import  pandas as pd
import  numpy as np
from sklearn.base import  clone
from sklearn.compose import ColumnTransformer , TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from matplotlib import pyplot as plt
import  seaborn as sns
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.svm import SVR
from  sklearn.pipeline import  Pipeline
from sklearn.model_selection import train_test_split , cross_val_score , KFold
import  optuna
import optuna.visualization.matplotlib as vis
from optuna.importance import FanovaImportanceEvaluator
from optuna.exceptions import ExperimentalWarning

import os
from sklearn.exceptions import ConvergenceWarning
import warnings
import joblib
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=ExperimentalWarning)
# 1 -Functions implement ploting distribution and wiskers

def distribution_value(nrow, ncols, data, x):
    fig, axes = plt.subplots(nrow, ncols, figsize=(12, 5))
    axes = axes.flatten()
    for i, col in enumerate(x):
        sns.histplot(data=data, x=col, ax=axes[i])
        axes[i].set_title(f'Distribution of {col}')

    for j in range(len(x), nrow * ncols):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig("../artifact/plots/distribution.png")
    plt.show()

def Wisker(nrow, ncols, data, x):
    fig, axes = plt.subplots(nrow, ncols, figsize=(12, 5))

    if nrow * ncols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, col in enumerate(x):
        sns.boxplot(data=data, x=col, ax=axes[i])
        axes[i].set_title(f'Wiskers of {col}')

    plt.tight_layout()
    plt.savefig("../artifact/plots/Wiskers.png")
    plt.show()

# 2- File paths

data_path = "../dataset/ENB2012_data.xlsx"
model_path = "../artifact/models"
history_heat_optuna_path = "../artifact/history_optuna/history_optuna_heat.db"
history_cool_optuna_path = "../artifact/history_optuna/history_optuna_cool.db"
sqlite_url_cool = f"sqlite:///{os.path.abspath(history_cool_optuna_path).replace('\\', '/')}"
sqlite_url_heat = f"sqlite:///{os.path.abspath(history_heat_optuna_path).replace('\\', '/')}"

# 3- Load dataset

df = pd.read_excel(data_path , sheet_name='Φύλλο1' )
df.columns = [    "Relative_Compactness", #Remove cus low score via permutation_importance
    "Surface_Area",
    "Wall_Area",
    "Roof_Area", #Remove cus low score via permutation_importance
    "Overall_Height",
    "Orientation",
    "Glazing_Area",
    "Glazing_Area_Distribution",
    "Heating_Load",
    "Cooling_Load"]

columns = [
    "Surface_Area",
    "Wall_Area",
    "Overall_Height",
    "Orientation",
    "Glazing_Area",
    "Glazing_Area_Distribution",
   ]

# 4- Dataset information. detect duplicate rows and remove it

print("Dataset information")
print(df.nunique())
print(df.corr().to_string())
print(df.describe().to_string())
print(df.isna().sum())
print(df.shape)
if df.duplicated().any():
    print(df[df.duplicated(keep=False)])
    df = df.drop_duplicates()
    print('removed duplicates rows')
else:
    print('No detected duplicates rows into dataset')

# 5 - Feature importance

model_imporatnce_cold = KNeighborsRegressor()
model_imporatnce_heat = KNeighborsRegressor()

X_importance = df.drop(["Heating_Load","Cooling_Load",],axis=1)
Y_Heating = df["Heating_Load"]
Y_Cooling = df["Cooling_Load"]

model_imporatnce_cold.fit(X_importance,Y_Cooling)
model_imporatnce_heat.fit(X_importance,Y_Heating)
result_importance_cold = permutation_importance(model_imporatnce_cold,X_importance,Y_Cooling, scoring='neg_mean_squared_error')
result_importance_heat = permutation_importance(model_imporatnce_heat, X_importance, Y_Heating,scoring='neg_mean_squared_error'
)
importance_cold = result_importance_cold.importances_mean
importance_heat = result_importance_heat.importances_mean

print("Cooling feature importance")
for i,v in enumerate(importance_cold):
    print(f'feature:{i}, Score = {v}')

print("Heating feature importance")
for i,v in enumerate(importance_heat):
    print(f'feature:{i}, Score = {v}')

# 6 - Exploratory data analysis

distribution_value(3,3,X_importance,columns)
Wisker(3,3,X_importance,columns)

plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation between all columns")
plt.tight_layout()
plt.savefig("../artifact/plots/Correlation.png")
plt.show()

plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Heating_Load", y="Cooling_Load",
                hue="Overall_Height", palette="Set1")
plt.title("Heating load vs cooling load")
plt.tight_layout()
plt.savefig("../artifact/plots/Heatingload_vs_coolingload.png")
plt.show()

plt.figure(figsize=(7, 5))
sns.lineplot(data=df, x="Glazing_Area", y="Heating_Load",
             hue="Overall_Height", marker="o", palette="Set1", errorbar=None)
plt.title("Heating load vs glazing area, by height")
plt.tight_layout()
plt.savefig("../artifact/plots/Heatingload_vs_glazingArea_by_height.png")
plt.show()


targets = ["Heating_Load", "Cooling_Load"]

summary_height = df.groupby("Overall_Height")[targets].agg(["count", "mean", "min", "max", "std"]).round(2)
print("Load summary by building height")
print(summary_height.to_string())

table = df.pivot_table(index="Overall_Height", columns="Glazing_Area",
                       values="Heating_Load", aggfunc="mean").round(1)

table.index = ["Height " + str(h) + " m" for h in table.index]
table.columns = [str(int(g * 100)) + "% windows" for g in table.columns]

print("Mean heating load")
print(table.to_string())

plt.figure(figsize=(7, 3))
sns.heatmap(table, annot=True, fmt=".1f", cmap="YlOrRd")
plt.title("Mean heating load")
plt.tight_layout()
plt.savefig("../artifact/plots/MeanHeatingLoad.png")
plt.show()

mean_by_glazing = df.groupby("Glazing_Area")[targets].mean()
overall_mean = df[targets].mean()
gap_percent = (mean_by_glazing - overall_mean) / overall_mean * 100
gap_percent.columns = ["Heating_Load_gap_%", "Cooling_Load_gap_%"]
table_gap = pd.concat([mean_by_glazing.round(2), gap_percent.round(1)], axis=1)
print("Load difference by glazing area")
print(table_gap.to_string())

# 7 - Feature selection

X = df.drop(["Heating_Load","Cooling_Load","Relative_Compactness","Roof_Area"],axis=1)

# 8 - Train test split

x_train_heat,x_test_heat,y_train_heat,y_test_heat = train_test_split(X,Y_Heating,test_size=0.35,random_state=42)
x_train_cool,x_test_cool,y_train_cool,y_test_cool = train_test_split(X,Y_Cooling,test_size=0.35,random_state=42)

# 9 - Preprocessing

preprocessor = ColumnTransformer(transformers=[
    ('num',StandardScaler(),[
    "Surface_Area",
    "Wall_Area",
    "Overall_Height","Glazing_Area"]),
    ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False,drop='first').set_output(transform='pandas'),[ "Orientation"
    ,
    "Glazing_Area_Distribution"])
])

# 10 - Optuna objective functions

def svr_heat_objecctive(trial):
    kernel =  trial.suggest_categorical('kernel',['linear','rbf','poly'])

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
    k_fold = KFold(n_splits = 5 , shuffle=True ,random_state=42)
    cros_val =np.sqrt(-cross_val_score(model,x_train_heat, y_train_heat,cv = k_fold, scoring='neg_mean_squared_error').mean())

    return  cros_val


def svr_cool_objecctive(trial):
    kernel =  trial.suggest_categorical('kernel',['linear','rbf','poly'])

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
    k_fold = KFold(n_splits = 5 , shuffle=True ,random_state=42)
    cros_val = np.sqrt(-cross_val_score(model,x_train_cool, y_train_cool,cv = k_fold, scoring='neg_mean_squared_error').mean())

    return  cros_val

# 11 - Optuna study

N_TRIALS = 30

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


# 12 -  visualize optuna

# Optimization history
vis.plot_optimization_history(study_heat)
plt.gcf().suptitle("Heating Load")
plt.tight_layout()
plt.savefig("../artifact/plots/optimization_history_heat.png", dpi=300, bbox_inches="tight")
plt.show()

vis.plot_optimization_history(study_cool)
plt.gcf().suptitle("Cooling Load")
plt.tight_layout()
plt.savefig( "../artifact/plots/optimization_history_cool.png", dpi=300, bbox_inches="tight")
plt.show()

# Parameter importances
vis.plot_param_importances(study_heat, evaluator=FanovaImportanceEvaluator())
plt.gcf().suptitle("Heating Load")
plt.tight_layout()
plt.savefig( "../artifact/plots/param_importances_heat.png", dpi=300, bbox_inches="tight")
plt.show()

vis.plot_param_importances(study_cool, evaluator=FanovaImportanceEvaluator())
plt.gcf().suptitle("Cooling Load")
plt.tight_layout()
plt.savefig( "../artifact/plots/param_importances_cool.png", dpi=300, bbox_inches="tight")
plt.show()




# 13 - Build final SVR parameters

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

# 14 - Final models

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

# 15 - Model training and prediction

model_heat.fit(x_train_heat,y_train_heat)
model_cool.fit(x_train_cool,y_train_cool)
y_hat_heat = model_heat.predict(x_test_heat)
y_hat_cold = model_cool.predict(x_test_cool)

# 16 - Model evaluation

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

# 17 - Cross validation

kfold = KFold(shuffle=True,random_state=42,n_splits=6)
cros_val_cool =np.sqrt(-cross_val_score(model_cool,x_train_cool,y_train_cool,cv=kfold,
                                        scoring = 'neg_mean_squared_error')).mean()
cros_val_heat = np.sqrt(-cross_val_score(model_heat,x_train_heat,y_train_heat,cv=kfold,
                                        scoring = 'neg_mean_squared_error')).mean()

print("Cooling cross validation RMSE")
print(cros_val_cool)
print("Heating cross validation RMSE")
print(cros_val_heat)

# 18 - Clone and fit final models

print("Final model training")
print("Saving models in artifact/models")

final_model_heat = clone(model_heat)
final_model_cool = clone(model_cool)

final_model_cool.fit(X,Y_Cooling)
final_model_heat.fit(X,Y_Heating)

# 19 - Save models

joblib.dump(final_model_heat,'../artifact/models/SVR_Heating.joblib')
joblib.dump(final_model_cool,'../artifact/models/SVR_Cooling.joblib')

