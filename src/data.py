from dataclasses import dataclass
from typing import Tuple, Optional
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from logger import logger

@dataclass
class DatasetConfig:
    dataset: str = "built_in"
    data_path: Optional[str] = None
    target: Optional[str] = None
    test_size: float = 0.2
    random_state: int = 42


def load_dataset(cfg: DatasetConfig) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load dataset based on configuration.

    Args:
        cfg: DatasetConfig instance specifying dataset parameters

    Returns:
        Tuple of (features DataFrame, target Series)
    """
    logger.info(f"Loading dataset: {cfg.dataset}")

    if cfg.dataset == "built_in":
        logger.debug("Loading breast cancer dataset")
        ds = load_breast_cancer(as_frame=True)
        frame = ds.frame.copy()
        y = frame["target"] if "target" in frame.columns else pd.Series(ds.target, name="target")
        X = frame.drop(columns=["target"]) if "target" in frame.columns else frame
    elif cfg.dataset == "csv":
        if not cfg.data_path or not cfg.target:
            logger.error("Missing data_path or target column name for CSV dataset")
            raise ValueError("data_path and target must be specified for CSV dataset")
        logger.debug(f"Loading CSV dataset from {cfg.data_path}")
        frame = pd.read_csv(cfg.data_path)
        y = frame[cfg.target]
        X = frame.drop(columns=[cfg.target])
    else:
        logger.error(f"Unknown dataset type: {cfg.dataset}")
        raise ValueError(f"Unknown dataset: {cfg.dataset}")

    logger.info(f"Dataset loaded successfully. Shape: {X.shape}")
    return X, y


def train_val_split(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: DatasetConfig
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and validation sets.

    Args:
        X: Feature DataFrame
        y: Target Series
        cfg: DatasetConfig instance containing split parameters

    Returns:
        Tuple of (X_train, X_val, y_train, y_val)
    """
    logger.info(f"Splitting data with test_size={cfg.test_size}")
    splits = train_test_split(X, y, test_size=cfg.test_size,
                            random_state=cfg.random_state, stratify=y)
    logger.debug(f"Train set shape: {splits[0].shape}, Test set shape: {splits[1].shape}")
    return splits


def basic_eda(X: pd.DataFrame, y: pd.Series, output_dir: str) -> None:
    """
    Perform basic exploratory data analysis and save plots.

    Args:
        X: Feature DataFrame
        y: Target Series
        output_dir: Directory to save plots
    """
    logger.info("Performing basic exploratory data analysis")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Class distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x=y)
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(out_path / "class_distribution.png")
    plt.close()
    logger.debug("Saved class distribution plot")

    # Feature correlations
    plt.figure(figsize=(12, 10))
    sns.heatmap(X.corr(), annot=False, cmap='coolwarm', center=0)
    plt.title("Feature Correlations")
    plt.tight_layout()
    plt.savefig(out_path / "feature_correlations.png")
    plt.close()
    logger.debug("Saved feature correlations plot")

    logger.info("Basic EDA completed")
