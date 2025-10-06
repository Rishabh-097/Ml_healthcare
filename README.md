# Healthcare ML Project

A machine learning project for healthcare classification tasks with comprehensive model evaluation, cross-validation, and explainability features.

## Project Overview

This project implements a machine learning pipeline for healthcare classification with the following features:
- Multiple classification models (Logistic Regression, Random Forest, Gradient Boosting)
- Data preprocessing and feature engineering
- Cross-validation and model evaluation
- Model explainability and feature importance analysis
- Automated visualization generation
- Performance metrics reporting

## Project Structure

```
├── src/                # Source code
│   ├── data.py          # Data loading and processing
│   ├── preprocess.py    # Data preprocessing utilities
│   ├── models.py        # Model definitions and configurations
│   ├── train.py         # Training pipeline
│   ├── evaluate.py      # Model evaluation
│   ├── cv.py            # Cross-validation
│   ├── explain.py       # Model explainability
│   └── utils.py         # Utility functions
├── outputs/            # Model outputs and visualizations
│   ├── model_logistic_regression.pkl  # Trained logistic regression model
│   ├── model_random_forest.pkl        # Trained random forest model
│   ├── model_gradient_boosting.pkl    # Trained gradient boosting model
│   ├── metrics.json     # Performance metrics
│   └── plots/           # Generated visualizations
└── reports/            # Analysis reports
    ├── explainability_notes.md
    └── model_comparison.pptx
```

## Requirements

The project requires Python 3.x and the following dependencies:
- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.11.0
- shap >= 0.45.0
- python-pptx >= 0.6.21
- typing-extensions >= 4.0.0
- tqdm >= 4.65.0
- pytest >= 7.0.0 (for testing)
- black >= 22.0.0 (for code formatting)
- pylint >= 2.15.0 (for code quality checks)

## Installation

Install all required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Loading and Preprocessing

The preprocessing pipeline supports various data preparation steps:

#### Dataset Configuration
```bash

# Use custom CSV dataset
python src/preprocess.py --dataset csv --data_path path/to/data.csv --target target_column
```

#### Preprocessing Options
```bash
# Numerical feature imputation
python src/preprocess.py --num_impute median  # Options: median, mean

# Categorical feature imputation
python src/preprocess.py --cat_impute most_frequent  # Options: most_frequent, constant
python src/preprocess.py --cat_fill_value missing    # Value for constant imputation

# Feature scaling
python src/preprocess.py --scaler standard  # Options: standard, minmax, none
```

### 2. Model Training

After preprocessing, you can train various models using the training script. Each model will be saved with a specific name based on its type:

#### Basic Usage
```bash
# Train and save as model_random_forest.pkl (default)
python src/train.py --model rf

# Train and save as model_logistic_regression.pkl
python src/train.py --model logreg

# Train and save as model_gradient_boosting.pkl
python src/train.py --model gb
```

#### Model Selection Arguments
```bash
# Choose model type
python src/train.py --model logreg  # Logistic Regression
python src/train.py --model rf      # Random Forest (default)
python src/train.py --model gb      # Gradient Boosting
```

#### Training Configuration
```bash
# Set random seed and test split size
python src/train.py --seed 42 --test_size 0.2

# Enable class balancing
python src/train.py --class_weight balanced
```

#### Complete Training Example
```bash
python src/train.py \
    --model rf \
    --dataset csv \
    --data_path data/patients.csv \
    --target diagnosis \
    --seed 42 \
    --test_size 0.2 \
    --class_weight balanced
```

### 3. Model Evaluation

Evaluate a specific trained model by providing its path:
```bash
# Evaluate logistic regression model
python src/evaluate.py --model_path outputs/model_logistic_regression.pkl

# Evaluate random forest model
python src/evaluate.py --model_path outputs/model_random_forest.pkl

# Evaluate gradient boosting model
python src/evaluate.py --model_path outputs/model_gradient_boosting.pkl
```

### 4. Cross-Validation

Run cross-validation analysis:
```bash
python src/cv.py --folds 5 --models logreg rf gb --class_weight balanced
```

### 5. Model Explainability

Generate model explanations for a specific model:
```bash
# Generate explanations for logistic regression model
python src/explain.py --model_path outputs/model_logistic_regression.pkl --make_pptx

# Generate explanations for random forest model
python src/explain.py --model_path outputs/model_random_forest.pkl --make_pptx

# Generate explanations for gradient boosting model
python src/explain.py --model_path outputs/model_gradient_boosting.pkl --make_pptx
```

## Model Details

### Logistic Regression
- Linear classification model
- Suitable for binary classification
- Supports class weight balancing
- Provides feature importance through coefficients

### Random Forest
- Ensemble of decision trees (300 estimators)
- Good for complex, non-linear relationships
- Handles both numerical and categorical features
- Provides feature importance through impurity reduction

### Gradient Boosting
- Boosted tree ensemble
- High performance on structured data
- Handles imbalanced datasets well
- Provides feature importance through boosting

## Output Files

The following files are generated in the outputs directory:

- Model files (based on training):
  - `outputs/model_logistic_regression.pkl`: Trained logistic regression pipeline
  - `outputs/model_random_forest.pkl`: Trained random forest pipeline
  - `outputs/model_gradient_boosting.pkl`: Trained gradient boosting pipeline
- `outputs/metrics.json`: Performance metrics for each model
- `outputs/train_meta.json`: Training metadata and configuration
- `outputs/plots/`: Generated visualizations
  - ROC curves
  - Precision-Recall curves
  - Confusion matrices
  - Feature importance plots

## Reports

- `reports/explainability_notes.md`: Detailed model interpretation
- `reports/model_comparison.pptx`: Model comparison analysis
- `reports/explainability_report.pptx`: Comprehensive explainability report

## Evaluation Metrics

The following metrics are used to evaluate model performance:
- Accuracy
- F1 Score
- ROC-AUC Score
- Confusion Matrix

## Visualizations

The project generates various visualizations:
- ROC Curves
- Precision-Recall Curves
- Confusion Matrices
- Feature Importance Plots
- Cross-validation Performance Plots

## Complete Project Flow

### 1. Full Pipeline Sequence

```mermaid
graph TD
    A[Load Data] --> B[Preprocess Data]
    B --> C[Train Models]
    C --> D[Evaluate Models]
    D --> E[Cross-Validation]
    D --> F[Generate Explanations]
    F --> G[Create Reports]
```

### 2. Detailed Component Flow

#### 2.1 Data Pipeline
1. **Data Loading** (`data.py`):
   ```bash
   python src/preprocess.py --dataset csv --data_path data/patients.csv --target diagnosis
   ```
   - Loads raw data from CSV or built-in dataset
   - Performs initial data validation
   - Outputs: X (features) and y (target variables)

2. **Preprocessing** (`preprocess.py`):
   - Takes raw data from data.py
   - Applies specified preprocessing steps:
     ```bash
     python src/preprocess.py \
         --num_impute median \
         --cat_impute most_frequent \
         --scaler standard
     ```
   - Outputs: Preprocessed data ready for training

#### 2.2 Model Pipeline
3. **Model Training** (`train.py`):
   - Takes preprocessed data
   - Trains specified model:
     ```bash
     python src/train.py --model rf --class_weight balanced
     ```
   - Saves model with specific name:
     - Logistic Regression → `model_logistic_regression.pkl`
     - Random Forest → `model_random_forest.pkl`
     - Gradient Boosting → `model_gradient_boosting.pkl`
   - Outputs: Trained model pipeline and training metadata

4. **Model Evaluation** (`evaluate.py`):
   - Takes trained model
   - Runs evaluation:
     ```bash
     python src/evaluate.py --model_path outputs/model_random_forest.pkl
     ```
   - Outputs:
     - metrics.json
     - ROC curves
     - Confusion matrices
     - PR curves

#### 2.3 Analysis Pipeline
5. **Cross-Validation** (`cv.py`):
   - Takes preprocessed data and model configurations
   - Runs k-fold cross-validation:
     ```bash
     python src/cv.py --folds 5 --models rf logreg gb
     ```
   - Outputs:
     - cv_results.csv
     - Cross-validation performance plots

6. **Model Explainability** (`explain.py`):
   - Takes trained model and test data
   - Generates explanations:
     ```bash
     python src/explain.py \
         --model_path outputs/model_random_forest.pkl \
         --make_pptx
     ```
   - Outputs:
     - Feature importance plots
     - SHAP value plots
     - Explainability reports

### 3. Example Complete Workflow

Here's a complete workflow example showing how to run the entire pipeline:

```bash
# 1. Load and preprocess data
python src/preprocess.py \
    --dataset csv \
    --data_path data/patients.csv \
    --target diagnosis \
    --num_impute median \
    --cat_impute most_frequent \
    --scaler standard

# 2. Train multiple models
python src/train.py --model logreg --class_weight balanced
python src/train.py --model rf --class_weight balanced
python src/train.py --model gb --class_weight balanced

# 3. Evaluate each model
python src/evaluate.py --model_path outputs/model_logistic_regression.pkl
python src/evaluate.py --model_path outputs/model_random_forest.pkl
python src/evaluate.py --model_path outputs/model_gradient_boosting.pkl

# 4. Run cross-validation
python src/cv.py --folds 5 --models logreg rf gb --class_weight balanced

# 5. Generate explanations for best model (assuming RF performed best)
python src/explain.py \
    --model_path outputs/model_random_forest.pkl \
    --make_pptx \
    --write_notes
```

### 4. Output Structure After Pipeline Execution

```
outputs/
├── models/
│   ├── model_logistic_regression.pkl
│   ├── model_random_forest.pkl
│   └── model_gradient_boosting.pkl
├── metrics/
│   ├── metrics.json            # Model performance metrics
│   ├── cv_results.csv          # Cross-validation results
│   └── train_meta.json         # Training metadata
├── plots/
│   ├── roc_curve.png
│   ├── pr_curve.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── cv_accuracy_mean.png
│   └── cv_roc_auc_mean.png
└── reports/
    ├── explainability_notes.md
    ├── model_comparison.pptx
    └── explainability_report.pptx
```

### 5. Data Flow Between Components

Each component generates outputs that serve as inputs for subsequent steps:

1. `data.py` → Raw data → `preprocess.py`
2. `preprocess.py` → Preprocessed data → `train.py`
3. `train.py` → Trained models → `evaluate.py`, `cv.py`, `explain.py`
4. `evaluate.py`, `cv.py` → Metrics → Reports
5. `explain.py` → Explanations → Final reports

The entire pipeline is designed to be modular, allowing you to:
- Run individual components independently
- Experiment with different models
- Compare model performances
- Generate comprehensive reports for model selection
