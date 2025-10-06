import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from data import DatasetConfig, load_dataset
from preprocess import build_preprocessor
from models import ModelConfig, make_model
from sklearn.pipeline import Pipeline
from logger import logger
from utils import save_json

def parse_args():
    ap=argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--models', nargs='*', default=['logreg','rf','gb'])
    ap.add_argument('--class_weight', choices=['none','balanced'], default='none')
    ap.add_argument('--make_pptx', action='store_true'); return ap.parse_args()

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def evaluate_model(name, X, y, seed, folds, class_weight):
    skf=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    accs=[]; f1s=[]; aucs=[]
    for tr,te in skf.split(X,y):
        Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y.iloc[tr],y.iloc[te]
        pre,_,_=build_preprocessor(Xtr)
        pipe=Pipeline([('pre',pre),('est',make_model(ModelConfig(name=name, random_state=seed, class_weight=(None if class_weight=='none' else 'balanced'))))])
        kw={}
        if class_weight=='balanced' and name=='gb':
            sw=compute_sample_weight(class_weight='balanced', y=ytr); kw['est__sample_weight']=sw
        pipe.fit(Xtr,ytr, **kw)
        y_pred=pipe.predict(Xte); proba=getattr(pipe,'predict_proba',None)
        if proba is not None: y_proba=pipe.predict_proba(Xte)[:,1]
        else:
            df=getattr(pipe,'decision_function',None)
            y_proba=((s:=df(Xte))-s.min())/(s.max()-s.min()+1e-9) if df is not None else None
        accs.append(accuracy_score(yte,y_pred)); f1s.append(f1_score(yte,y_pred))
        if y_proba is not None:
            try: aucs.append(roc_auc_score(yte,y_proba))
            except: pass
    return {'accuracy_mean':float(np.mean(accs)),'accuracy_std':float(np.std(accs)),'f1_mean':float(np.mean(f1s)),'f1_std':float(np.std(f1s)),'roc_auc_mean':(float(np.mean(aucs)) if aucs else float('nan')),'roc_auc_std':(float(np.std(aucs)) if aucs else float('nan'))}

def plot_metric(df, metric, outpath):
    plt.figure(); plt.bar(df['model'], df[metric]); plt.title(metric.replace('_',' ').title()); plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(outpath); plt.close()

def run_cv(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, random_state: int = 42) -> dict:
    """
    Run cross-validation for different model configurations.

    Args:
        X: Feature DataFrame
        y: Target Series
        n_splits: Number of CV folds
        random_state: Random seed for reproducibility

    Returns:
        Dictionary containing CV results
    """
    logger.info(f"Starting {n_splits}-fold cross-validation")

    # Initialize results dictionary
    results = {
        'models': [],
        'accuracy': [],
        'f1': [],
        'roc_auc': [],
        'fold_metrics': {}
    }

    # Models to evaluate
    models = ['logreg', 'rf', 'gb']
    logger.info(f"Models to evaluate: {models}")

    # Create CV splitter
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for model_name in models:
        logger.info(f"Evaluating {model_name}")
        model_metrics = {
            'accuracy': [],
            'f1': [],
            'roc_auc': []
        }

        # Initialize model
        model = make_model(ModelConfig(name=model_name, random_state=random_state))

        # Perform CV
        logger.debug(f"Running cross-validation for {model_name}")
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
            logger.debug(f"Processing fold {fold}/{n_splits}")

            # Split data
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # Build preprocessor
            pre, _, _ = build_preprocessor(X_train)
            X_train_proc = pre.fit_transform(X_train)
            X_val_proc = pre.transform(X_val)

            # Train and evaluate
            model.fit(X_train_proc, y_train)
            y_pred = model.predict(X_val_proc)
            y_proba = model.predict_proba(X_val_proc)[:, 1] if hasattr(model, 'predict_proba') else None

            # Calculate metrics
            fold_metrics = {
                'accuracy': accuracy_score(y_val, y_pred),
                'f1': f1_score(y_val, y_pred)
            }
            if y_proba is not None:
                fold_metrics['roc_auc'] = roc_auc_score(y_val, y_proba)

            # Store metrics
            for metric, value in fold_metrics.items():
                model_metrics[metric].append(value)

            logger.debug(f"Fold {fold} metrics: {fold_metrics}")

        # Calculate mean metrics
        mean_metrics = {
            metric: np.mean(values) for metric, values in model_metrics.items()
        }
        std_metrics = {
            metric: np.std(values) for metric, values in model_metrics.items()
        }

        logger.info(f"{model_name} mean metrics: {mean_metrics}")
        logger.debug(f"{model_name} std metrics: {std_metrics}")

        # Store results
        results['models'].append(model_name)
        for metric in ['accuracy', 'f1', 'roc_auc']:
            if metric in mean_metrics:
                results[metric].append(mean_metrics[metric])
        results['fold_metrics'][model_name] = model_metrics

    return results


def plot_cv_results(results: dict, output_dir: str) -> None:
    """
    Plot cross-validation results.

    Args:
        results: Dictionary containing CV results
        output_dir: Directory to save plots
    """
    logger.info("Plotting cross-validation results")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    metrics = ['accuracy', 'f1', 'roc_auc']

    for metric in metrics:
        if metric not in results:
            continue

        logger.debug(f"Generating plot for {metric}")
        plt.figure(figsize=(10, 6))
        plt.bar(results['models'], results[metric])
        plt.title(f'Mean {metric.upper()} Score by Model')
        plt.ylabel(metric.upper())
        plt.xticks(rotation=45)

        # Add value labels on top of bars
        for i, v in enumerate(results[metric]):
            plt.text(i, v, f'{v:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(output_path / f'cv_{metric}_mean.png')
        plt.close()
        logger.debug(f"Saved {metric} plot")


def main():
    """Main cross-validation function."""
    try:
        logger.info("Starting cross-validation analysis")

        # Load data
        cfg = DatasetConfig()
        X, y = load_dataset(cfg)
        logger.info(f"Dataset loaded. Shape: {X.shape}")

        # Run cross-validation
        results = run_cv(X, y)

        # Plot results
        plot_cv_results(results, 'outputs/plots')

        # Save results
        save_json(results, 'outputs/cv_results.json')
        logger.info("Cross-validation completed successfully")

    except Exception as e:
        logger.error("Cross-validation failed", exc_info=True)
        raise


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.error(f"CV process failed: {str(e)}", exc_info=True)
        raise
