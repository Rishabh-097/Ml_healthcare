import argparse
import pickle
from pathlib import Path
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from data import DatasetConfig, load_dataset, train_val_split, basic_eda
from models import ModelConfig, make_model
from preprocess import build_preprocessor
from utils import ensure_dir, save_json
from logger import logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()

    # Dataset configuration
    parser.add_argument('--dataset', choices=['built_in', 'csv'], default='built_in',
                      help='Dataset to use')
    parser.add_argument('--data_path', help='Path to CSV dataset')
    parser.add_argument('--target', help='Target column name for CSV dataset')

    # Model configuration
    parser.add_argument('--model', choices=['logreg', 'rf', 'gb'], default='rf',
                      help='Model type to train')
    parser.add_argument('--seed', type=int, default=42,
                      help='Random seed for reproducibility')
    parser.add_argument('--test_size', type=float, default=0.2,
                      help='Proportion of dataset to use for testing')

    # Preprocessing configuration
    parser.add_argument('--num_impute', choices=['median', 'mean'], default='median',
                      help='Numerical imputation strategy')
    parser.add_argument('--cat_impute', choices=['most_frequent', 'constant'],
                      default='most_frequent', help='Categorical imputation strategy')
    parser.add_argument('--cat_fill_value', default='missing',
                      help='Fill value for constant categorical imputation')
    parser.add_argument('--scaler', choices=['standard', 'minmax', 'none'],
                      default='standard', help='Feature scaling method')
    parser.add_argument('--class_weight', choices=['none', 'balanced'],
                      default='none', help='Class weighting strategy')

    return parser.parse_args()


def save_model(pipe: Pipeline, model_type: str, base_path: str = 'outputs') -> str:
    """
    Save trained model pipeline to disk with model type in filename.

    Args:
        pipe: Trained sklearn Pipeline
        model_type: Type of model ('logreg', 'rf', or 'gb')
        base_path: Base output directory path

    Returns:
        str: Path where model was saved
    """
    model_names = {
        'logreg': 'logistic_regression',
        'rf': 'random_forest',
        'gb': 'gradient_boosting'
    }

    model_name = model_names.get(model_type, model_type)
    output_path = Path(base_path) / f"model_{model_name}.pkl"

    logger.debug(f"Saving {model_name} model to {output_path}")
    ensure_dir(str(output_path.parent))
    with open(output_path, 'wb') as f:
        pickle.dump({'pipeline': pipe}, f)
    logger.info(f"Model saved successfully to {output_path}")
    return str(output_path)


def main():
    """Main training function."""
    # Parse arguments and setup
    args = parse_args()
    logger.info("Starting model training process")
    logger.info(f"Configuration: {vars(args)}")

    cfg = DatasetConfig(
        dataset=args.dataset,
        data_path=args.data_path,
        target=args.target,
        test_size=args.test_size,
        random_state=args.seed
    )

    try:
        # Load and analyze data
        logger.info("Loading dataset...")
        X, y = load_dataset(cfg)
        logger.info(f"Dataset loaded successfully. Shape: {X.shape}")

        logger.info("Performing basic EDA...")
        basic_eda(X, y, 'outputs/plots')

        # Split data
        logger.info("Splitting dataset into train/test sets...")
        Xtr, Xte, ytr, yte = train_val_split(X, y, cfg)
        logger.info(f"Train set shape: {Xtr.shape}, Test set shape: {Xte.shape}")

        # Build preprocessing pipeline
        logger.info("Building preprocessing pipeline...")
        pre, num_cols, cat_cols = build_preprocessor(
            Xtr,
            args.num_impute,
            args.cat_impute,
            args.cat_fill_value,
            args.scaler
        )
        logger.info(f"Preprocessor built with {len(num_cols)} numerical and "
                   f"{len(cat_cols)} categorical features")

        # Initialize model
        logger.info(f"Initializing {args.model} model...")
        model = make_model(
            ModelConfig(
                name=args.model,
                random_state=args.seed,
                class_weight=None if args.class_weight == 'none' else 'balanced'
            )
        )

        # Create and fit pipeline
        logger.info("Creating and fitting pipeline...")
        pipe = Pipeline([('pre', pre), ('est', model)])
        fit_kwargs = {}

        # Handle class weights for gradient boosting
        if args.class_weight == 'balanced' and args.model == 'gb':
            logger.debug("Computing balanced class weights...")
            sw = compute_sample_weight(class_weight='balanced', y=ytr)
            fit_kwargs['est__sample_weight'] = sw

        pipe.fit(Xtr, ytr, **fit_kwargs)
        logger.info("Model training completed successfully")

        # Save model and metadata
        logger.info("Saving model and metadata...")
        model_path = save_model(pipe, args.model)
        save_json(
            {
                'ok': True,
                'model_type': args.model,
                'model_path': model_path,
                'preprocessing': {
                    'num_impute': args.num_impute,
                    'cat_impute': args.cat_impute,
                    'scaler': args.scaler
                },
                'data_shape': {
                    'train': Xtr.shape,
                    'test': Xte.shape
                }
            },
            'outputs/train_meta.json'
        )
        logger.info("Training process completed successfully")

    except Exception as e:
        logger.error("Training process failed", exc_info=True)
        raise


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.error(f"Training failed: {str(e)}", exc_info=True)
        raise
