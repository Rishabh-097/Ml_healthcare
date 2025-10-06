from typing import Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer

from logger import logger

def build_preprocessor(
    X: pd.DataFrame,
    num_impute='median',
    cat_impute='most_frequent',
    cat_fill_value='missing',
    scaler='standard'
) -> Tuple[ColumnTransformer, list, list]:
    """
    Build a preprocessing pipeline for numerical and categorical features.

    Args:
        X: Input DataFrame
        num_impute: Strategy for numerical imputation ('median' or 'mean')
        cat_impute: Strategy for categorical imputation ('most_frequent' or 'constant')
        cat_fill_value: Value to use when cat_impute is 'constant'
        scaler: Scaling strategy ('standard', 'minmax', or None)

    Returns:
        Tuple of (ColumnTransformer, numerical columns, categorical columns)
    """
    logger.info("Building preprocessing pipeline...")

    # Identify numerical and categorical columns
    num = X.select_dtypes(include=['number']).columns.tolist()
    cat = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    logger.info(f"Found {len(num)} numerical and {len(cat)} categorical features")

    # Build numerical pipeline
    num_steps = [('imputer', SimpleImputer(strategy=num_impute))]
    logger.debug(f"Numerical imputation strategy: {num_impute}")

    if scaler == 'standard':
        num_steps.append(('scaler', StandardScaler()))
        logger.debug("Using StandardScaler for numerical features")
    elif scaler == 'minmax':
        num_steps.append(('scaler', MinMaxScaler()))
        logger.debug("Using MinMaxScaler for numerical features")

    num_pipe = Pipeline(num_steps)

    # Build categorical pipeline
    cat_strategy = 'constant' if cat_impute == 'constant' else cat_impute
    cat_imputer = SimpleImputer(strategy=cat_strategy, fill_value=cat_fill_value)
    logger.debug(f"Categorical imputation strategy: {cat_strategy}")

    cat_pipe = Pipeline([
        ('imputer', cat_imputer),
        ('enc', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine pipelines
    pre = ColumnTransformer(
        [('num', num_pipe, num),
         ('cat', cat_pipe, cat)],
        remainder='drop'
    )

    logger.info("Preprocessing pipeline built successfully")
    return pre, num, cat
