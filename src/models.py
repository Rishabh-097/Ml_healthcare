from dataclasses import dataclass
from typing import Optional
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from logger import logger

@dataclass
class ModelConfig:
    name: str = "logreg"
    random_state: int = 42
    class_weight: Optional[str] = None


def make_model(cfg: ModelConfig):
    """
    Create a model instance based on the configuration.

    Args:
        cfg: ModelConfig instance containing model parameters

    Returns:
        sklearn model instance

    Raises:
        ValueError: If model name is unknown
    """
    logger.info(f"Creating model: {cfg.name}")
    logger.debug(f"Model parameters - random_state: {cfg.random_state}, class_weight: {cfg.class_weight}")

    if cfg.name == 'logreg':
        logger.debug("Initializing Logistic Regression")
        return LogisticRegression(max_iter=1000, class_weight=cfg.class_weight)

    if cfg.name == 'rf':
        logger.debug("Initializing Random Forest with 300 estimators")
        return RandomForestClassifier(
            n_estimators=300,
            random_state=cfg.random_state,
            class_weight=cfg.class_weight
        )

    if cfg.name == 'gb':
        logger.debug("Initializing Gradient Boosting")
        return GradientBoostingClassifier(random_state=cfg.random_state)

    logger.error(f"Unknown model name: {cfg.name}")
    raise ValueError(f"Unknown model: {cfg.name}")
