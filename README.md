# Data Mining Project - Food Processing Classification

## Project Overview
This project implements binary classifiers to identify food items that are **not ultra-processed** (positive class). The goal is to distinguish between ultra-processed foods (class 3) and all other food categories (classes 0, 1, 2).

## Team
- Team ID: T01
- Author: Gabriel Urbina

## Project Structure

### Part 1: Exploratory Data Analysis (EDA)
- Data structure analysis
- Target distribution analysis
- Descriptive statistics
- Visualizations (histograms, boxplots, correlation heatmaps)

### Part 2: Data Preprocessing
- Feature cleaning and selection
- Missing value handling
- Feature encoding (one-hot encoding for categorical, scaling for numeric)
- Class imbalance handling using SMOTE
- Train/Validation/Test split (70%/15%/15%)

### Part 3: Classification Models
Implements four classification models:

1. **Baseline Classifier** - Majority class predictor
2. **Decision Tree** - With hyperparameter tuning
3. **Random Forest** - With hyperparameter tuning
4. **Logistic Regression** - With hyperparameter tuning

All models are evaluated using:
- Accuracy
- Precision
- Recall
- F1 Score
- AUC (Area Under ROC Curve)

## Files

- `main.py` - Main script containing EDA, preprocessing, and classification
- `product_data.csv` - Input dataset
- `t01_preprocessed_data.pkl` - Saved preprocessed data (generated)
- `t01_model_comparison.csv` - Model comparison results (generated)
- `t01_detailed_results.pkl` - Detailed results with best parameters (generated)

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

## Usage

```bash
python main.py
```

## Results

Model comparison results are saved to `t01_model_comparison.csv` and detailed results (including best hyperparameters) are saved to `t01_detailed_results.pkl`.

## Notes

- Random seed is set to 1 (TeamID 01) for reproducibility
- All generated files use the `t01_` prefix as required
- Preprocessed data is saved for easy reloading in future runs

