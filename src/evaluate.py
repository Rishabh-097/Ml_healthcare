import argparse
import pickle
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from data import DatasetConfig, load_dataset, train_val_split
from utils import ensure_dir, save_json
from logger import logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True, help='Path to the trained model')
    return parser.parse_args()


def plot_confusion_matrix(yte, y_pred, output_path):
    """Create and save confusion matrix plot."""
    logger.debug("Generating confusion matrix plot")
    plt.figure()
    cm = confusion_matrix(yte, y_pred)
    plt.imshow(cm)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')

    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, str(cm[i, j]), ha='center', va='center')

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.debug(f"Saved confusion matrix plot to {output_path}")


def main():
    """Main evaluation function."""
    args = parse_args()
    logger.info(f"Starting model evaluation using model from {args.model_path}")

    # Load data
    logger.info("Loading dataset")
    X, y = load_dataset(DatasetConfig())
    Xtr, Xte, ytr, yte = train_val_split(X, y, DatasetConfig())
    logger.info(f"Test set shape: {Xte.shape}")

    # Load model
    try:
        logger.info("Loading model")
        with open(args.model_path, 'rb') as f:
            pipe = pickle.load(f)['pipeline']
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

    # Generate predictions
    logger.info("Generating predictions")
    y_pred = pipe.predict(Xte)

    # Get probability predictions if available
    proba = getattr(pipe, 'predict_proba', None)
    if proba is not None:
        y_proba = pipe.predict_proba(Xte)[:, 1]
        logger.debug("Generated probability predictions")
    else:
        df = getattr(pipe, 'decision_function', None)
        if df is not None:
            logger.debug("Using decision function for probability scores")
            scores = df(Xte)
            y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        else:
            logger.warning("No probability predictions available")
            y_proba = None

    # Calculate metrics
    logger.info("Calculating performance metrics")
    metrics = {
        'accuracy': float(accuracy_score(yte, y_pred)),
        'f1': float(f1_score(yte, y_pred))
    }

    if y_proba is not None:
        metrics['roc_auc'] = float(roc_auc_score(yte, y_proba))

    # Generate plots
    logger.info("Generating evaluation plots")
    ensure_dir('outputs/plots')

    # Confusion matrix
    plot_confusion_matrix(yte, y_pred, 'outputs/plots/confusion_matrix.png')

    # ROC and PR curves if probabilities are available
    if y_proba is not None:
        logger.debug("Generating ROC curve")
        plt.figure()
        RocCurveDisplay.from_predictions(yte, y_proba)
        plt.title('ROC Curve')
        plt.tight_layout()
        plt.savefig('outputs/plots/roc_curve.png')
        plt.close()

        logger.debug("Generating Precision-Recall curve")
        plt.figure()
        PrecisionRecallDisplay.from_predictions(yte, y_proba)
        plt.title('Precision-Recall Curve')
        plt.tight_layout()
        plt.savefig('outputs/plots/pr_curve.png')
        plt.close()

    # Save metrics
    logger.info("Saving evaluation metrics")
    save_json(metrics, 'outputs/metrics.json')
    logger.info(f"Evaluation metrics: {json.dumps(metrics, indent=2)}")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}", exc_info=True)
        raise
