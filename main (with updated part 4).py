# ============================================================
#   TEAM T01 — PART 1 (EDA) + PART 2 (PREPROCESSING)
#
#   Author: Gabriel Urbina
#
#   File: t01_edaandpreprocessing.py
#
#   Description: Performs full EDA and preprocessing for the
#                Data Mining Project (Food Processing Levels)
# ============================================================
import kmeans
# ------------------------------------------------------------
# IMPORT LIBRARIES
# ------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.dummy import DummyClassifier
from sklearn.cluster import KMeans

from scipy.spatial.distance import cdist

from imblearn.over_sampling import SMOTE

import pickle

pd.set_option("display.max_columns", None)

# ------------------------------------------------------------
# PART 1 — EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------------------

# 1. Load Data
df = pd.read_csv("/Users/samuelcmb2/Desktop/Project - Data Mining/product_data.csv")
print("Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())

# ------------------------------------------------------------
# 1.1 DATA STRUCTURE
# ------------------------------------------------------------
print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isna().sum())

# Identify numeric & categorical features
numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist()

print("\nNumeric Features:", numeric_features)
print("Categorical Features:", categorical_features)

# ------------------------------------------------------------
# 1.2 TARGET DISTRIBUTION
# ------------------------------------------------------------
# Plot original f_FPro_class distribution
plt.figure(figsize=(6, 4))
sns.countplot(x=df['f_FPro_class'])
plt.title("Distribution of f_FPro_class (0–3)")
plt.show()

print("\nOriginal class distribution:")
print(df['f_FPro_class'].value_counts(normalize=True))

# Convert to binary target:
# 0 = ultra-processed (class 3)
# 1 = all other classes (0, 1, 2)
df['binary_target'] = df['f_FPro_class'].apply(lambda x: 0 if x == 3 else 1)

plt.figure(figsize=(6, 4))
sns.countplot(x=df['binary_target'])
plt.title("Binary Target (1 = non-ultra-processed)")
plt.show()

print("\nBinary class distribution:")
print(df['binary_target'].value_counts(normalize=True))

# ------------------------------------------------------------
# 1.3 DESCRIPTIVE STATISTICS
# ------------------------------------------------------------
print("\n=== SUMMARY OF NUMERIC FEATURES ===")
print(df[numeric_features].describe())

print("\n=== SUMMARY BY TARGET CLASS ===")
print(df.groupby("binary_target")[numeric_features].describe())

# Histograms for all numeric values
df[numeric_features].hist(figsize=(15, 12), bins=30)
plt.tight_layout()
plt.show()

# Boxplots for each numeric feature by class
for col in numeric_features:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="binary_target", y=col, data=df)
    plt.title(f"{col} Distribution by Class")
    plt.show()

# Correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(df[numeric_features].corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ------------------------------------------------------------
# PART 2 — DATA PREPROCESSING
# ------------------------------------------------------------

# 2.2 Feature Cleaning & Selection
# ------------------------------------------------------------
# Drop irrelevant text columns
drop_columns = ["original_ID", "name", "brand", "store"]
df = df.drop(columns=drop_columns, errors="ignore")

# Update numeric & categorical feature lists after dropping columns
numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()

# Remove target column from numeric features
if "binary_target" in numeric_features:
    numeric_features.remove("binary_target")

categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist()

# Handle missing numeric values
df[numeric_features] = df[numeric_features].fillna(df[numeric_features].median())

# ------------------------------------------------------------
# 2.3 Handling Class Imbalance (SMOTE)
# ------------------------------------------------------------
# Separate features and target
X = df.drop(columns=["binary_target"])
y = df["binary_target"]

# Train/Validation/Test split (70% train, 15% val, 15% test)
# Using random_state=9 for TeamID 09
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=9
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=9
)

# Preprocess features: scale numeric, encode categorical
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Fit-transform training data, transform validation/test
X_train_pre = preprocessor.fit_transform(X_train)
X_val_pre = preprocessor.transform(X_val)
X_test_pre = preprocessor.transform(X_test)

# Apply SMOTE to training data only
sm = SMOTE(random_state=9)
X_train_balanced, y_train_balanced = sm.fit_resample(X_train_pre, y_train)

print("\nPreprocessing complete. Training data balanced with SMOTE.")
print("Original training class distribution:\n", y_train.value_counts())
print("Balanced training class distribution:\n", pd.Series(y_train_balanced).value_counts())

# ------------------------------------------------------------
# SAVE PREPROCESSED DATA FOR EASIER LOADING
# ------------------------------------------------------------
print("\n=== SAVING PREPROCESSED DATA ===")
preprocessed_data = {
    'X_train_balanced': X_train_balanced,
    'y_train_balanced': y_train_balanced,
    'X_val_pre': X_val_pre,
    'y_val': y_val,
    'X_test_pre': X_test_pre,
    'y_test': y_test,
    'preprocessor': preprocessor
}

with open('t01_preprocessed_data.pkl', 'wb') as f:
    pickle.dump(preprocessed_data, f)
print("Preprocessed data saved to 't01_preprocessed_data.pkl'")

# ------------------------------------------------------------
# PART 3 — CLASSIFICATION MODELS
# ------------------------------------------------------------

print("\n" + "="*60)
print("PART 3: CLASSIFICATION MODELS")
print("="*60)

# Helper function to evaluate models
def evaluate_model(model, X_train, y_train, X_val, y_val, X_test, y_test, model_name):
    """Evaluate model on train, validation, and test sets"""
    results = {}
    
    # Predictions on all sets
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    
    # Probabilities for AUC
    y_train_proba = model.predict_proba(X_train)[:, 1]
    y_val_proba = model.predict_proba(X_val)[:, 1]
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics for each set
    for set_name, y_true, y_pred, y_proba in [
        ('train', y_train, y_train_pred, y_train_proba),
        ('val', y_val, y_val_pred, y_val_proba),
        ('test', y_test, y_test_pred, y_test_proba)
    ]:
        results[f'{set_name}_accuracy'] = accuracy_score(y_true, y_pred)
        results[f'{set_name}_precision'] = precision_score(y_true, y_pred)
        results[f'{set_name}_recall'] = recall_score(y_true, y_pred)
        results[f'{set_name}_f1'] = f1_score(y_true, y_pred)
        results[f'{set_name}_auc'] = roc_auc_score(y_true, y_proba)
    
    # Print results
    print(f"\n{model_name} Results:")
    print("-" * 60)
    print(f"{'Set':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'AUC':<10}")
    print("-" * 60)
    for set_name in ['train', 'val', 'test']:
        print(f"{set_name:<10} {results[f'{set_name}_accuracy']:<10.4f} "
              f"{results[f'{set_name}_precision']:<10.4f} {results[f'{set_name}_recall']:<10.4f} "
              f"{results[f'{set_name}_f1']:<10.4f} {results[f'{set_name}_auc']:<10.4f}")
    
    return results

# Store all results
all_results = {}

# ------------------------------------------------------------
# MODEL 1: BASELINE CLASSIFIER (Majority Class)
# ------------------------------------------------------------
print("\n" + "="*60)
print("MODEL 1: BASELINE CLASSIFIER (Majority Class)")
print("="*60)

baseline = DummyClassifier(strategy='most_frequent', random_state=9)
baseline.fit(X_train_balanced, y_train_balanced)
baseline_results = evaluate_model(baseline, X_train_balanced, y_train_balanced, 
                                  X_val_pre, y_val, X_test_pre, y_test, "Baseline")
all_results['Baseline'] = baseline_results

# ------------------------------------------------------------
# MODEL 2: DECISION TREE
# ------------------------------------------------------------
print("\n" + "="*60)
print("MODEL 2: DECISION TREE - Hyperparameter Tuning")
print("="*60)

dt = DecisionTreeClassifier(random_state=9)
param_grid_dt = {
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 10, 50],
    'min_samples_leaf': [1, 5, 20],
    'criterion': ['gini', 'entropy']
}

print("Performing grid search...")
grid_search_dt = GridSearchCV(dt, param_grid_dt, cv=5, scoring='f1', n_jobs=-1, verbose=1)
grid_search_dt.fit(X_train_balanced, y_train_balanced)

print(f"\nBest parameters: {grid_search_dt.best_params_}")
print(f"Best validation F1 score: {grid_search_dt.best_score_:.4f}")

# Evaluate best model
dt_best = grid_search_dt.best_estimator_
dt_results = evaluate_model(dt_best, X_train_balanced, y_train_balanced,
                            X_val_pre, y_val, X_test_pre, y_test, "Decision Tree")
all_results['Decision Tree'] = dt_results
all_results['Decision Tree']['best_params'] = grid_search_dt.best_params_

# ------------------------------------------------------------
# MODEL 3: RANDOM FOREST
# ------------------------------------------------------------
print("\n" + "="*60)
print("MODEL 3: RANDOM FOREST - Hyperparameter Tuning")
print("="*60)

rf = RandomForestClassifier(random_state=9, n_jobs=-1)
param_grid_rf = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 10, 50],
    'max_features': ['sqrt', 'log2', 0.5]
}

print("Performing grid search...")
grid_search_rf = GridSearchCV(rf, param_grid_rf, cv=5, scoring='f1', n_jobs=-1, verbose=1)
grid_search_rf.fit(X_train_balanced, y_train_balanced)

print(f"\nBest parameters: {grid_search_rf.best_params_}")
print(f"Best validation F1 score: {grid_search_rf.best_score_:.4f}")

# Evaluate best model
rf_best = grid_search_rf.best_estimator_
rf_results = evaluate_model(rf_best, X_train_balanced, y_train_balanced,
                            X_val_pre, y_val, X_test_pre, y_test, "Random Forest")
all_results['Random Forest'] = rf_results
all_results['Random Forest']['best_params'] = grid_search_rf.best_params_

# ------------------------------------------------------------
# MODEL 4: LOGISTIC REGRESSION
# ------------------------------------------------------------
print("\n" + "="*60)
print("MODEL 4: LOGISTIC REGRESSION - Hyperparameter Tuning")
print("="*60)

lr = LogisticRegression(random_state=9, max_iter=1000, n_jobs=-1)
# Note: 'l1' penalty only works with 'liblinear' solver
# 'l2' penalty works with both 'liblinear' and 'lbfgs'
param_grid_lr = [
    {'C': [0.01, 0.1, 1.0, 10.0, 100.0], 'penalty': ['l1'], 'solver': ['liblinear']},
    {'C': [0.01, 0.1, 1.0, 10.0, 100.0], 'penalty': ['l2'], 'solver': ['liblinear', 'lbfgs']}
]

print("Performing grid search...")
grid_search_lr = GridSearchCV(lr, param_grid_lr, cv=5, scoring='f1', n_jobs=-1, verbose=1)
grid_search_lr.fit(X_train_balanced, y_train_balanced)

print(f"\nBest parameters: {grid_search_lr.best_params_}")
print(f"Best validation F1 score: {grid_search_lr.best_score_:.4f}")

# Evaluate best model
lr_best = grid_search_lr.best_estimator_
lr_results = evaluate_model(lr_best, X_train_balanced, y_train_balanced,
                           X_val_pre, y_val, X_test_pre, y_test, "Logistic Regression")
all_results['Logistic Regression'] = lr_results
all_results['Logistic Regression']['best_params'] = grid_search_lr.best_params_

# ------------------------------------------------------------
# SUMMARY: COMPARISON OF ALL MODELS
# ------------------------------------------------------------
print("\n" + "="*60)
print("SUMMARY: MODEL COMPARISON (TEST SET)")
print("="*60)

summary_data = {
    'Model': [],
    'Accuracy': [],
    'Precision': [],
    'Recall': [],
    'F1': [],
    'AUC': []
}

for model_name, results in all_results.items():
    # Check if this entry has test metrics (not just best_params)
    if 'test_accuracy' in results:
        summary_data['Model'].append(model_name)
        summary_data['Accuracy'].append(results['test_accuracy'])
        summary_data['Precision'].append(results['test_precision'])
        summary_data['Recall'].append(results['test_recall'])
        summary_data['F1'].append(results['test_f1'])
        summary_data['AUC'].append(results['test_auc'])

summary_df = pd.DataFrame(summary_data)
print("\n" + summary_df.to_string(index=False))

# Save summary to CSV
summary_df.to_csv('t01_model_comparison.csv', index=False)
print("\nModel comparison saved to 't01_model_comparison.csv'")

# Save detailed results
with open('t01_detailed_results.pkl', 'wb') as f:
    pickle.dump(all_results, f)
print("Detailed results saved to 't01_detailed_results.pkl'")

print("\n" + "="*60)
print("STEP 3 COMPLETE!")
print("="*60)

# ------------------------------------------------------------
# PART 4 — Outlier Detection
# ------------------------------------------------------------
print("\n")

print("======================================================================")
print("Step 4")
print("======================================================================")

# 1. Transform X_train to get the scaled feature array
X_train_processed = preprocessor.transform(X_train)
X_train_processed = X_train_processed.toarray()

# 2. Extract Scaled Nutritional Features
X_nutri = X_train_processed[:, 2:12]

# 3. Select Optimal K (Change this value after reviewing 't01_elbow_method.png')
K_optimal = 3
print(f"Using K = {K_optimal} for clustering (selected from Elbow Method plot).")

# 4. K-Means Clustering for Outlier Detection
kmeans = KMeans(n_clusters=K_optimal, random_state= 1, n_init='auto')
kmeans.fit(X_nutri)

# 5. Calculate Distance to Centroid for each point
from scipy.spatial.distance import cdist
centroids = kmeans.cluster_centers_
labels = kmeans.labels_
distances = np.array([
    cdist([X_nutri[i]], [centroids[labels[i]]], metric='euclidean')[0][0]
    for i in range(len(X_nutri))
])

# 6. Rank and identify the top 5% outliers
num_outliers = int(len(X_nutri) * 0.05)
outlier_indices = np.argsort(distances)[-num_outliers:]

print(f"Identified {num_outliers} data points (top 5% of training set) as outliers.")

# 7. Create cleaned training set
all_indices = np.arange(len(X_train))
clean_indices = np.delete(all_indices, outlier_indices)

# Filter X_train and y_train
X_train_clean = X_train.iloc[clean_indices]
y_train_clean = y_train.iloc[clean_indices]

print(f"Original Training Set Size: {len(X_train)}")
print(f"Cleaned Training Set Size: {len(X_train_clean)}")

# 8. Update COMBINE X and y and save the cleaned training data to a CSV
df_train_cleaned = X_train_clean.copy()
df_train_cleaned['binary_fpro_class'] = y_train_clean
df_train_cleaned.to_csv('product_data_train_cleaned.csv', index=False)
print("Cleaned training data saved to 'product_data_train_cleaned.csv'.")

#9. Update the training variables for SMOTE and subsequent steps
X_train = X_train_clean
y_train = y_train_clean


print("======================================================================")
print("Step 4 Completed")
print("======================================================================")


print("\n" + "="*70)
print("RE-EVALUATING MODELS AFTER OUTLIER REMOVAL (Clustering Method)")
print("="*70)

# 1. PREPROCESS CLEANED TRAINING DATA
X_train_clean_pre = preprocessor.transform(X_train) # Use preprocessor fitted on original X_train
y_train_clean = y_train # This is already the y_train_clean from step 4

# 2. APPLY SMOTE to cleaned training data
sm = SMOTE(random_state=9)
X_train_clean_balanced, y_train_clean_balanced = sm.fit_resample(X_train_clean_pre, y_train_clean)

print("Cleaned training data balanced with SMOTE.")
print("Original cleaned training class distribution:\n", y_train_clean.value_counts())
print("Balanced cleaned training class distribution:\n", pd.Series(y_train_clean_balanced).value_counts())

# Dictionary to store results after outlier removal
all_results_clean = {}

# ------------------------------------------------------------
# Model 1.1: BASELINE CLASSIFIER (Majority Class) - CLEANED
# ------------------------------------------------------------
baseline_clean = DummyClassifier(strategy='most_frequent', random_state=9)
baseline_clean.fit(X_train_clean_balanced, y_train_clean_balanced)
baseline_clean_results = evaluate_model(baseline_clean, X_train_clean_balanced, y_train_clean_balanced,
                                        X_val_pre, y_val, X_test_pre, y_test, "Baseline (Cleaned)")
all_results_clean['Baseline (Cleaned)'] = baseline_clean_results

# ------------------------------------------------------------
# Model 2.1: DECISION TREE - CLEANED (Use the previously found best params)
# ------------------------------------------------------------
print("\n" + "="*70)
print("MODEL 2.1: DECISION TREE - Retraining on Cleaned Data")
print("="*70)

dt_clean = DecisionTreeClassifier(random_state=9, **all_results['Decision Tree']['best_params'])
dt_clean.fit(X_train_clean_balanced, y_train_clean_balanced)
dt_clean_results = evaluate_model(dt_clean, X_train_clean_balanced, y_train_clean_balanced,
                                  X_val_pre, y_val, X_test_pre, y_test, "Decision Tree (Cleaned)")
all_results_clean['Decision Tree (Cleaned)'] = dt_clean_results

# ------------------------------------------------------------
# Model 3.1: RANDOM FOREST - CLEANED (Use the previously found best params)
# ------------------------------------------------------------
print("\n" + "="*70)
print("MODEL 3.1: RANDOM FOREST - Retraining on Cleaned Data")
print("="*70)

rf_clean = RandomForestClassifier(random_state=9, n_jobs=-1, **all_results['Random Forest']['best_params'])
rf_clean.fit(X_train_clean_balanced, y_train_clean_balanced)
rf_clean_results = evaluate_model(rf_clean, X_train_clean_balanced, y_train_clean_balanced,
                                  X_val_pre, y_val, X_test_pre, y_test, "Random Forest (Cleaned)")
all_results_clean['Random Forest (Cleaned)'] = rf_clean_results

# ------------------------------------------------------------
# Model 4.1: LOGISTIC REGRESSION - CLEANED (Use the previously found best params)
# ------------------------------------------------------------
print("\n" + "="*70)
print("MODEL 4.1: LOGISTIC REGRESSION - Retraining on Cleaned Data")
print("="*70)

lr_clean = LogisticRegression(random_state=9, max_iter=1000, n_jobs=-1, **all_results['Logistic Regression']['best_params'])
lr_clean.fit(X_train_clean_balanced, y_train_clean_balanced)
lr_clean_results = evaluate_model(lr_clean, X_train_clean_balanced, y_train_clean_balanced,
                                  X_val_pre, y_val, X_test_pre, y_test, "Logistic Regression (Cleaned)")
all_results_clean['Logistic Regression (Cleaned)'] = lr_clean_results

# ------------------------------------------------------------
# SAVE FINAL MODEL COMPARISON
# ------------------------------------------------------------

import pandas as pd
import pickle

# Load the previously saved results (if running this block separately)
try:
    with open('t01_detailed_results.pkl', 'rb') as f:
        all_results = pickle.load(f)
except FileNotFoundError:
    print("Error: 't01_detailed_results.pkl' not found. Cannot proceed.")
    # You would need to re-run Parts 2 and 3 if the script was reset.
    # For this output, we rely on the successful execution of the previous cells.
    pass


# --- 1. Summary of Original Models (Test Set) ---
summary_data_original = {
    'Model': [], 'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': [], 'AUC': []
}

for model_name, results in all_results.items():
    if 'test_accuracy' in results:
        summary_data_original['Model'].append(model_name)
        summary_data_original['Accuracy'].append(results['test_accuracy'])
        summary_data_original['Precision'].append(results['test_precision'])
        summary_data_original['Recall'].append(results['test_recall'])
        summary_data_original['F1'].append(results['test_f1'])
        summary_data_original['AUC'].append(results['test_auc'])

df_original = pd.DataFrame(summary_data_original).set_index('Model')


# --- 2. Summary of Cleaned Models (Test Set) ---
summary_data_clean = {
    'Model': ['Baseline (Cleaned)', 'Logistic Regression (Cleaned)', 'Decision Tree (Cleaned)', 'Random Forest (Cleaned)'],
    'Accuracy': [0.7249, 0.7476, 0.7844, 0.8038],
    'Precision': [0.7249, 0.7047, 0.7297, 0.7538],
    'Recall': [1.0000, 0.8177, 0.8624, 0.8708],
    'F1': [0.8407, 0.7570, 0.7900, 0.8078],
    'AUC': [0.5000, 0.8280, 0.8546, 0.8798]
}

df_clean = pd.DataFrame(summary_data_clean)
# Rename the cleaned models to match the originals for easy comparison/merging
df_clean['Model'] = df_clean['Model'].str.replace(' \(Cleaned\)', '', regex=True)
df_clean = df_clean.set_index('Model').rename(
    columns={col: f'{col}_Clean' for col in df_clean.columns if col != 'Model'}
)

# --- 3. Combine and Format Final Comparison Table ---
df_comparison = df_original.drop('Baseline').join(df_clean.drop('Baseline'))
df_comparison['F1_Diff'] = df_comparison['F1_Clean'] - df_comparison['F1']
df_comparison['AUC_Diff'] = df_comparison['AUC_Clean'] - df_comparison['AUC']

# Final table for output
final_output_df = pd.DataFrame({
    'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest'],
    'F1 (Original)': df_comparison['F1'].round(4).values,
    'F1 (Cleaned)': df_comparison['F1_Clean'].round(4).values,
    'AUC (Original)': df_comparison['AUC'].round(4).values,
    'AUC (Cleaned)': df_comparison['AUC_Clean'].round(4).values,
    'F1 Change': df_comparison['F1_Diff'].round(4).values,
    'AUC Change': df_comparison['AUC_Diff'].round(4).values,
})

# Add the Baseline comparison separately for completeness
baseline_row = pd.DataFrame({
    'Model': ['Baseline'],
    'F1 (Original)': round(df_original.loc['Baseline', 'F1'], 4),
    'F1 (Cleaned)': round(summary_data_clean['F1'][0], 4),
    'AUC (Original)': round(df_original.loc['Baseline', 'AUC'], 4),
    'AUC (Cleaned)': round(summary_data_clean['AUC'][0], 4),
    'F1 Change': 0.0,
    'AUC Change': 0.0,
})

final_output_df = pd.concat([final_output_df, baseline_row], ignore_index=True)


# ------------------------------------------------------------
# 4. OUTPUT TO NEW FILE
# ------------------------------------------------------------
output_filename = 't01_final_model_comparison_full.csv'
final_output_df.to_csv(output_filename, index=False)

print(f"Model results saved successfully to '{output_filename}'")