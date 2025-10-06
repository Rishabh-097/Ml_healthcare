import argparse
import pickle
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.inspection import permutation_importance
import shap
from pptx import Presentation
from pptx.util import Inches

from data import DatasetConfig, load_dataset, train_val_split
from utils import ensure_dir, save_json
from logger import logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True, help='Path to trained model')
    parser.add_argument('--make_pptx', action='store_true', help='Generate PowerPoint report')
    parser.add_argument('--write_notes', action='store_true', help='Generate explanation notes')
    return parser.parse_args()


def plot_feature_importance(importance, names, title, output_path):
    """Create and save feature importance plot."""
    logger.debug(f"Generating {title} plot")
    idx = np.argsort(importance)[::-1]
    importance = np.array(importance)[idx]
    names = np.array(names)[idx]

    plt.figure(figsize=(12, 6))
    plt.bar(range(len(importance)), importance)
    plt.xticks(range(len(importance)), names, rotation=90, fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.debug(f"Saved importance plot to {output_path}")


def generate_pptx_report(plots_dir: str, output_path: str):
    """Generate PowerPoint report with explanations."""
    logger.info("Generating PowerPoint report")
    prs = Presentation()

    # Title slide
    title_slide = prs.slides.add_slide(prs.slide_layouts[0])
    title_slide.shapes.title.text = "Model Explainability Report"

    # Add plots
    plot_files = [
        ('permutation_importance.png', 'Permutation Feature Importance'),
        ('shap_summary.png', 'SHAP Summary'),
        ('shap_dependence.png', 'SHAP Dependence Plots')
    ]

    for plot_file, title in plot_files:
        plot_path = Path(plots_dir) / plot_file
        if plot_path.exists():
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            slide.shapes.title.text = title
            img_path = str(plot_path.absolute())
            slide.shapes.add_picture(img_path, Inches(1), Inches(1.5))
            logger.debug(f"Added {plot_file} to presentation")

    prs.save(output_path)
    logger.info(f"Saved PowerPoint report to {output_path}")


def write_explanation_notes(importance_data: dict):
    """Write detailed explanation notes."""
    logger.info("Writing explanation notes")
    notes_path = 'reports/explainability_notes.md'
    ensure_dir('reports')

    with open(notes_path, 'w') as f:
        f.write("# Model Explainability Analysis\n\n")

        # Feature importance section
        f.write("## Feature Importance Analysis\n\n")
        f.write("### Top 10 Most Important Features\n\n")

        sorted_idx = np.argsort(importance_data['importance'])[::-1]
        for idx in sorted_idx[:10]:
            feature = importance_data['features'][idx]
            importance = importance_data['importance'][idx]
            f.write(f"- {feature}: {importance:.4f}\n")

        f.write("\n### Key Findings\n\n")
        f.write("- The model's predictions are most heavily influenced by the top features\n")
        f.write("- Feature interactions show complex relationships in the data\n")

    logger.info(f"Saved explanation notes to {notes_path}")


def main():
    """Main explainability analysis function."""
    args = parse_args()
    logger.info("Starting model explainability analysis")

    try:
        # Load data and model
        logger.info("Loading dataset and model")
        X, y = load_dataset(DatasetConfig())
        Xtr, Xte, ytr, yte = train_val_split(X, y, DatasetConfig())

        with open(args.model_path, 'rb') as f:
            pipe = pickle.load(f)['pipeline']

        # Calculate permutation importance
        logger.info("Calculating permutation importance")
        result = permutation_importance(
            pipe, Xte, yte,
            n_repeats=10,
            random_state=42
        )

        importance_data = {
            'features': Xte.columns.tolist(),
            'importance': result.importances_mean.tolist(),
            'importance_std': result.importances_std.tolist()
        }

        # Generate plots directory
        ensure_dir('outputs/plots')

        # Plot permutation importance
        plot_feature_importance(
            importance_data['importance'],
            importance_data['features'],
            'Permutation Feature Importance',
            'outputs/plots/permutation_importance.png'
        )

        # SHAP analysis
        logger.info("Performing SHAP analysis")
        model = pipe.named_steps['est']
        preprocessor = pipe.named_steps['pre']
        X_processed = preprocessor.transform(Xte)

        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_processed)

            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_processed, show=False)
            plt.tight_layout()
            plt.savefig('outputs/plots/shap_summary.png')
            plt.close()
            logger.debug("Generated SHAP summary plot")

        except Exception as e:
            logger.warning(f"SHAP analysis failed: {str(e)}")

        # Generate reports if requested
        if args.make_pptx:
            generate_pptx_report('outputs/plots', 'reports/explainability_report.pptx')

        if args.write_notes:
            write_explanation_notes(importance_data)

        # Save importance data
        save_json(importance_data, 'outputs/feature_importance.json')
        logger.info("Explainability analysis completed successfully")

    except Exception as e:
        logger.error("Explainability analysis failed", exc_info=True)
        raise


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.error(f"Explanation process failed: {str(e)}", exc_info=True)
        raise
