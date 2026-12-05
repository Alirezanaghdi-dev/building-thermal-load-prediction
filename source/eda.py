"""
Exploratory Data Analysis (EDA), visualization, and feature importance module.


"""

import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.neighbors import KNeighborsRegressor


# 1 -Functions implement ploting distribution and wiskers

def distribution_value(nrow, ncols, data, x):
    """Plot histograms for the specified columns and save the figure.

    Args:
        nrow (int): Number of subplot rows.
        ncols (int): Number of subplot columns.
        data (pd.DataFrame): DataFrame containing the features to plot.
        x (list[str]): List of column names to plot distributions for.
    """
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
    """Plot boxplots (whiskers) for the specified columns and save the figure.

    Args:
        nrow (int): Number of subplot rows.
        ncols (int): Number of subplot columns.
        data (pd.DataFrame): DataFrame containing the features to plot.
        x (list[str]): List of column names to plot boxplots for.
    """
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


def run_feature_importance(df):
    """Compute and print permutation feature importance using KNeighborsRegressor for cooling and heating loads.

    Args:
        df (pd.DataFrame): Cleaned dataset DataFrame.

    Returns:
        pd.DataFrame: Feature matrix used for importance evaluation.
    """
    # - Feature importance

    model_imporatnce_cold = KNeighborsRegressor()
    model_imporatnce_heat = KNeighborsRegressor()

    X_importance = df.drop(["Heating_Load", "Cooling_Load", ], axis=1)
    Y_Heating = df["Heating_Load"]
    Y_Cooling = df["Cooling_Load"]

    model_imporatnce_cold.fit(X_importance, Y_Cooling)
    model_imporatnce_heat.fit(X_importance, Y_Heating)
    result_importance_cold = permutation_importance(model_imporatnce_cold, X_importance, Y_Cooling, scoring='neg_mean_squared_error')
    result_importance_heat = permutation_importance(model_imporatnce_heat, X_importance, Y_Heating, scoring='neg_mean_squared_error')
    importance_cold = result_importance_cold.importances_mean
    importance_heat = result_importance_heat.importances_mean

    print("Cooling feature importance")
    for i, v in enumerate(importance_cold):
        print(f'feature:{i}, Score = {v}')

    print("Heating feature importance")
    for i, v in enumerate(importance_heat):
        print(f'feature:{i}, Score = {v}')

    return X_importance


def run_eda(df, X_importance, columns):
    """Generate and save EDA plots and print grouped summary tables.

    Args:
        df (pd.DataFrame): Cleaned dataset DataFrame.
        X_importance (pd.DataFrame): Feature matrix for distribution and boxplot charts.
        columns (list[str]): List of feature column names to visualize.
    """
    # - Exploratory data analysis

    distribution_value(3, 3, X_importance, columns)
    Wisker(3, 3, X_importance, columns)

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
