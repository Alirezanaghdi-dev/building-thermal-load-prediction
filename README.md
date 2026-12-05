# Building Thermal Load Prediction (EDA & Hyperparameter Tuning)

An end-to-end machine learning and exploratory data analysis (EDA) project on the **ENB2012 Energy Efficiency** dataset. This repository covers data quality auditing, correlation and permutation feature importance analysis, architectural load profiling, preprocessing pipelines, **Optuna** hyperparameter optimization with fANOVA diagnostics, and training two independent **Support Vector Regression (SVR)** models to predict building **Heating Load** and **Cooling Load**.

## Project Structure

```
├── dataset/
│   └── ENB2012_data.xlsx
├── source/
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── main.py
│   ├── model.py
│   └── tuning.py
├── notebook/
│   └── energy_efficiency.ipynb
├── artifact/
│   ├── plots/
│   │   ├── distribution.png
│   │   ├── Wiskers.png
│   │   ├── Correlation.png
│   │   ├── Heatingload_vs_coolingload.png
│   │   ├── Heatingload_vs_glazingArea_by_height.png
│   │   ├── MeanHeatingLoad.png
│   │   ├── optimization_history_heat.png
│   │   ├── optimization_history_cool.png
│   │   ├── param_importances_heat.png
│   │   └── param_importances_cool.png
│   ├── history_optuna/
│   │   ├── history_optuna_heat.db
│   │   └── history_optuna_cool.db
│   └── models/
│       ├── SVR_Heating.joblib
│       └── SVR_Cooling.joblib
├── .gitignore
└── README.md
```

## Dataset Overview & Descriptive Statistics

The dataset (`ENB2012_data.xlsx`, sheet `Φύλλο1`) contains **768 building simulations** across **10 columns** (8 architectural input features and 2 continuous energy load targets), with **0 missing values** and **0 duplicate rows**.

| Feature / Target | Unique | Mean | Std | Min | Median (50%) | Max | Modeling Role | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `Relative_Compactness` | 12 | 0.76 | 0.11 | 0.62 | 0.75 | 0.98 | Dropped (collinear / low score) | 
| `Surface_Area` | 12 | 671.71 | 88.09 | 514.50 | 673.75 | 808.50 | Selected (Numerical) | 
| `Wall_Area` | 7 | 318.50 | 43.63 | 245.00 | 318.50 | 416.50 | Selected (Numerical) | 
| `Roof_Area` | 4 | 176.60 | 45.17 | 110.25 | 183.75 | 220.50 | Dropped (collinear / low score) | 
| `Overall_Height` | 2 | 5.25 | 1.75 | 3.50 | 5.25 | 7.00 | Selected (Numerical) | 
| `Orientation` | 4 | 3.50 | 1.12 | 2.00 | 3.50 | 5.00 | Selected (Categorical) | 
| `Glazing_Area` | 4 | 0.23 | 0.13 | 0.00 | 0.25 | 0.40 | Selected (Numerical) | 
| `Glazing_Area_Distribution` | 6 | 2.81 | 1.55 | 0.00 | 3.00 | 5.00 | Selected (Categorical) | 
| `Heating_Load` | 587 | 22.31 | 10.09 | 6.01 | 18.95 | 43.10 | Target 1 | 
| `Cooling_Load` | 636 | 24.59 | 9.51 | 10.90 | 22.08 | 48.03 | Target 2 | 

## Exploratory Data Analysis (EDA)

### 1. Feature Distributions & Outlier Check

All six selected features come from a structured experimental design with discrete, balanced levels and **no statistical outliers** in any feature distribution.

### 2. Correlation Analysis

* **Target-to-Target Correlation:** `Heating_Load` and `Cooling_Load` are tightly coupled (**r = 0.98**).

* **Strongest Target Drivers:** `Overall_Height` shows the highest positive linear correlation with both targets (**+0.89** Heating, **+0.90** Cooling), followed by `Roof_Area` (**-0.86** for both) and `Surface_Area` (**-0.66** Heating, **-0.67** Cooling).

* **Severe Multicollinearity:** `Relative_Compactness` and `Surface_Area` are nearly inverse duplicates (**r = -0.99**), while `Roof_Area` and `Overall_Height` correlate at **r = -0.97**.

* **Orientation:** Linear correlation with both loads is near zero (**-0.003** Heating, **+0.014** Cooling), indicating any directional effect is non-linear or interacts with glazing distribution.

### 3. Impact of Building Height (`Overall_Height`)

Buildings fall cleanly into two distinct height regimes (**3.5 m** and **7.0 m**, 384 samples each). Doubling building height more than doubles average thermal demand:

| Overall Height | Count | Heating Mean | Heating Min–Max | Heating Std | Cooling Mean | Cooling Min–Max | Cooling Std | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **3.5 m** | 384 | **13.34** | 6.01 – 19.52 | 2.67 | **16.07** | 10.90 – 22.73 | 2.42 | 
| **7.0 m** | 384 | **31.28** | 15.55 – 43.10 | 5.95 | **33.10** | 21.16 – 48.03 | 5.47 | 

### 4. Impact of Glazing Area & Height Interaction

Mean `Heating_Load` increases monotonically as window-to-floor ratio (`Glazing_Area`) rises from **0%** to **40%**, with the largest jump occurring between 0% and 10% glazing:

| Building Height | 0% Windows | 10% Windows | 25% Windows | 40% Windows | 
| ----- | ----- | ----- | ----- | ----- | 
| **Height 3.5 m** | 7.6 | 12.0 | 13.6 | 15.6 | 
| **Height 7.0 m** | 21.0 | 28.7 | 31.9 | 35.2 | 

Relative to the dataset-wide averages (`Heating_Load = 22.31`, `Cooling_Load = 24.59`), buildings without windows consume **36.0% less** heating and **19.9% less** cooling energy, whereas 40% glazing increases demand by **+13.9%** and **+9.5%**:

| Glazing Area | Mean Heating Load | Mean Cooling Load | Heating Load Gap (%) | Cooling Load Gap (%) | 
| ----- | ----- | ----- | ----- | ----- | 
| **0.00 (0%)** | 14.29 | 19.71 | \-36.0% | \-19.9% | 
| **0.10 (10%)** | 20.36 | 22.94 | \-8.7% | \-6.7% | 
| **0.25 (25%)** | 22.76 | 24.89 | +2.0% | +1.2% | 
| **0.40 (40%)** | 25.41 | 26.91 | +13.9% | +9.5% | 

## Feature Selection (Permutation Importance)

Using baseline `KNeighborsRegressor` models scored with `neg_mean_squared_error`, permutation importance was evaluated across all 8 input features:

| Index | Feature | Heating Importance Score | Cooling Importance Score | Decision | 
| ----- | ----- | ----- | ----- | ----- | 
| 0 | `Relative_Compactness` | -0.0007 | 0.0187 | **Dropped** | 
| 1 | `Surface_Area` | **113.2907** | **112.3930** | Retained | 
| 2 | `Wall_Area` | **15.3379** | **16.5403** | Retained | 
| 3 | `Roof_Area` | 0.5027 | 0.6871 | **Dropped** | 
| 4 | `Overall_Height` | 0.0000 | 0.0000 | Retained* | 
| 5 | `Orientation` | 0.1384 | 2.9516 | Retained | 
| 6 | `Glazing_Area` | 3.9949 | 2.4278 | Retained | 
| 7 | `Glazing_Area_Distribution` | 3.4248 | 4.1415 | Retained |

*\*`Overall_Height` registers 0.0 under unscaled KNN because larger-scale area features dominate Euclidean distances; due to its \~0.89–0.90 correlation with both loads, it is retained in the final 6-feature pipeline, while `Relative_Compactness` and `Roof_Area` are dropped to eliminate multicollinearity.*

## Modeling & Preprocessing Pipeline

1. **Train-Test Split:** 65% training / 35% testing (`random_state=42`) performed independently for `Heating_Load` and `Cooling_Load`.

2. **Feature Preprocessing (`ColumnTransformer`):**

   * **Numerical (4 features):** `StandardScaler` applied to `Surface_Area`, `Wall_Area`, `Overall_Height`, and `Glazing_Area`.

   * **Categorical (2 features):** `OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first')` applied to `Orientation` and `Glazing_Area_Distribution`.

3. **Target Scaling:** Each `Pipeline(preprocessor + SVR)` is wrapped inside `TransformedTargetRegressor(transformer=StandardScaler())` so the SVR margin (`epsilon`) and regularization (`C`) operate on standardized target scales.

## Optuna Hyperparameter Optimization & Diagnostics

Both models were tuned using **Optuna** (`TPESampler(seed=42)`, **30 trials**, 5-fold cross-validation RMSE objective) across `linear`, `rbf`, and `poly` SVR kernels, with full trial histories persisted in SQLite (`artifact/history_optuna/`).

### Best Hyperparameters

| Model | Kernel | Degree | C | Gamma | Coef0 | Epsilon | Shrinking | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Heating Load (`SVR_Heating`)** | `poly` | 4 | 20.9913 | 0.2159 | 1.6707 | 0.0060 | `False` | 
| **Cooling Load (`SVR_Cooling`)** | `poly` | 3 | 0.4580 | 0.7817 | 1.9732 | 0.0043 | `True` | 

### Optimization Convergence

Both studies drop rapidly from an initial RMSE of \~10 down to \~3–4 by Trial 2. The **Cooling Load** study reaches its best CV RMSE (\~2.44) at **Trial 16**, while the **Heating Load** study continues improving and converges to its optimum (\~1.36) at **Trial 26**.

### fANOVA Hyperparameter Importances

Evaluated with `FanovaImportanceEvaluator`, `epsilon` accounts for roughly half of the variance in objective performance for both models, followed by `kernel` selection and `shrinking`:

| Hyperparameter | Heating Load Importance | Cooling Load Importance | 
| ----- | ----- | ----- | 
| **`epsilon`** | **0.49** | **0.50** | 
| **`kernel`** | 0.38 | 0.28 | 
| **`shrinking`** | 0.13 | 0.22 | 

## Evaluation Results & Cross-Validation

After tuning, both models were evaluated on the 35% holdout test set and validated with **6-fold cross-validation** (`KFold(n_splits=6, shuffle=True, random_state=42)`) on the training set before being refit on 100% of the data and saved via `joblib`:

| Model | Test MAE | Test MSE | Test RMSE | Relative Error (RMSE / Mean) | 6-Fold CV RMSE | Exported Artifact | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Heating Load** | 0.7381 | 0.8497 | **0.9218** | **4.05%** | 1.2564 | `SVR_Heating.joblib` | 
| **Cooling Load** | 1.5074 | 4.0048 | **2.0012** | **7.99%** | 2.3970 | `SVR_Cooling.joblib` | 

* **Heating Load** achieves a low holdout error of **4.05%** relative RMSE (`MAE = 0.74`), with close alignment to its 6-fold CV RMSE (`1.26`).

* **Cooling Load** achieves **7.99%** relative RMSE (`MAE = 1.51`) and stable 6-fold CV performance (`2.40`), confirming strong generalization without overfitting.

## Setup & Usage

Install the required Python packages:

```
pip install pandas numpy scikit-learn matplotlib seaborn optuna openpyxl joblib jupyter

```

Ensure `dataset/ENB2012_data.xlsx` and the output directories (`artifact/plots`, `artifact/models`, `artifact/history_optuna`) exist, then run either the modular pipeline or the Jupyter notebook:

```
# Run modular Python pipeline
cd source
python main.py

# Or launch the Jupyter Notebook
cd notebook
jupyter notebook energy_efficiency.ipynb

```