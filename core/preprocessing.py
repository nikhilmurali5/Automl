import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder


# 🔥 STEP 1: CLEAN DATA (CRITICAL)
def clean_dataframe(df):
    df = df.copy()

    # Replace dirty tokens with NaN
    df.replace(["?", "NA", "N/A", "", "None"], np.nan, inplace=True)

    # Normalize string columns
    for col in df.select_dtypes(include=["object"]):
        df[col] = df[col].str.strip().str.lower()

    return df


# 🔥 STEP 2: BUILD PREPROCESSOR
def get_preprocessor(X):
    X = clean_dataframe(X)

    num_cols = X.select_dtypes(include=['int32', 'int64', 'float32', 'float64']).columns
    cat_cols = X.select_dtypes(include=['object', 'category']).columns

    # NUMERIC PIPELINE
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # CATEGORICAL PIPELINE
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False
        ))
    ])

    return ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ]
    )


# 🔥 STEP 3: TARGET ENCODING (SAFE)
def encode_target(y):
    y = pd.Series(y).copy()

    # Clean target
    y.replace(["?", "NA", "N/A", "", "None"], np.nan, inplace=True)
    y = y.dropna()

    # Normalize if string
    if y.dtype == "object":
        y = y.str.strip().str.lower()

    encoder = LabelEncoder()
    return encoder.fit_transform(y), encoder