"""

Data loading, cleaning, feature selection, splitting, and preprocessing module.

"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


def load_and_clean_data(data_path):
    """Load the dataset from an Excel file, rename columns, inspect info, and remove duplicates.

    Args:
        data_path (str): Path to the input Excel dataset file.

    Returns:
        pd.DataFrame: Cleaned DataFrame with renamed columns and duplicates removed.
    """
    # 1- Load dataset

    df = pd.read_excel(data_path, sheet_name='Φύλλο1')
    df.columns = [
        "Relative_Compactness", #Remove cus low score via permutation_importance
        "Surface_Area",
        "Wall_Area",
        "Roof_Area", #Remove cus low score via permutation_importance
        "Overall_Height",
        "Orientation",
        "Glazing_Area",
        "Glazing_Area_Distribution",
        "Heating_Load",
        "Cooling_Load"
    ]

    # 2- Dataset information. detect duplicate rows and remove it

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

    return df


def prepare_data(df):
    """Select features, split into train/test sets for heating and cooling loads, and build preprocessor.

    Args:
        df (pd.DataFrame): Cleaned dataset DataFrame.

    Returns:
        tuple: Contains selected features (X), target series (Y_Heating, Y_Cooling),
            train/test splits for heating and cooling loads, and the ColumnTransformer preprocessor.
    """
    Y_Heating = df["Heating_Load"]
    Y_Cooling = df["Cooling_Load"]

    # 1- Feature selection

    X = df.drop(["Heating_Load", "Cooling_Load", "Relative_Compactness", "Roof_Area"], axis=1)

    # 2 - Train test split

    x_train_heat, x_test_heat, y_train_heat, y_test_heat = train_test_split(X, Y_Heating, test_size=0.35, random_state=42)
    x_train_cool, x_test_cool, y_train_cool, y_test_cool = train_test_split(X, Y_Cooling, test_size=0.35, random_state=42)

    # 3 - Preprocessing

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), [
            "Surface_Area",
            "Wall_Area",
            "Overall_Height", "Glazing_Area"]),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first').set_output(transform='pandas'), [
            "Orientation",
            "Glazing_Area_Distribution"])
    ])

    return (
        X, Y_Heating, Y_Cooling,
        x_train_heat, x_test_heat, y_train_heat, y_test_heat,
        x_train_cool, x_test_cool, y_train_cool, y_test_cool,
        preprocessor
    )
