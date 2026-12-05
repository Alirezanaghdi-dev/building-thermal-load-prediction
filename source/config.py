"""
Configuration module for the Energy Efficiency project.

Defines file paths, Optuna SQLite database URLs, feature column names,
and hyperparameter tuning settings.

"""

import os

# File paths

data_path = "../dataset/ENB2012_data.xlsx"
model_path = "../artifact/models"
history_heat_optuna_path = "../artifact/history_optuna/history_optuna_heat.db"
history_cool_optuna_path = "../artifact/history_optuna/history_optuna_cool.db"
sqlite_url_cool = f"sqlite:///{os.path.abspath(history_cool_optuna_path).replace('\\', '/')}"
sqlite_url_heat = f"sqlite:///{os.path.abspath(history_heat_optuna_path).replace('\\', '/')}"

columns = [
    "Surface_Area",
    "Wall_Area",
    "Overall_Height",
    "Orientation",
    "Glazing_Area",
    "Glazing_Area_Distribution",
]

N_TRIALS = 30
