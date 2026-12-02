# =====================================================
# IMPORTS
# =====================================================
# Core data processing
import pandas as pd
import numpy as np

# Dataset splitting
from sklearn.model_selection import train_test_split

# Preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Modeling
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Evaluation metrics
from sklearn.metrics import accuracy_score, f1_score


# =====================================================
# PART B - TASK 1
# FRAME THE PROBLEM / CLASS BALANCE
# =====================================================
# Validate class distribution in the cleaned subscriber dataset.
# Reference:
# Total Subscribers = 2400
# Churned Subscribers = 514
# Churn Rate = 21.42%
# =====================================================

subscribers = pd.read_csv(
    "data/clean/subscribers.csv"
)

churned_count = subscribers["churned"].sum()

total_subscribers = len(subscribers)

churn_percentage = (
    churned_count / total_subscribers
) * 100

print("Total Subscribers:", total_subscribers)

print("Churned Subscribers:", churned_count)

print(
    "Churn Percentage:",
    round(churn_percentage, 2)
)


# =====================================================
# PART B - TASK 2(a)
# FEATURE ENGINEERING
# =====================================================
# Build recharge-derived behavioral features:
#
# n_success_6m  -> count of successful recharges
# n_failed_6m   -> count of failed recharges
# recency_days  -> days since most recent successful recharge
#
# Snapshot Date:
# 2026-03-31
# =====================================================

SNAP_DATE = pd.Timestamp("2026-03-31")


# Load clean datasets
subscribers = pd.read_csv(
    "data/clean/subscribers.csv"
)

recharges = pd.read_csv(
    "data/clean/recharges.csv"
)

# Convert recharge_date to datetime
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

# Count successful recharges by subscriber
success_counts = (
    recharges[
        recharges["status"] == "success"
    ]
    .groupby("subscriber_id")
    .size()
    .rename("n_success_6m")
)

# Count failed recharges by subscriber
failed_counts = (
    recharges[
        recharges["status"] == "failed"
    ]
    .groupby("subscriber_id")
    .size()
    .rename("n_failed_6m")
)

# Most recent successful recharge date
last_success = (
    recharges[
        recharges["status"] == "success"
    ]
    .groupby("subscriber_id")
    ["recharge_date"]
    .max()
)

# Calculate recency in days
recency_days = (
    SNAP_DATE - last_success
).dt.days.rename("recency_days")

# Join engineered features to subscriber table
model_df = subscribers.merge(
    success_counts,
    on="subscriber_id",
    how="left"
)

model_df = model_df.merge(
    failed_counts,
    on="subscriber_id",
    how="left"
)

model_df = model_df.merge(
    recency_days,
    on="subscriber_id",
    how="left"
)

# Subscribers with no recharge history receive 0 counts
model_df["n_success_6m"] = (
    model_df["n_success_6m"]
    .fillna(0)
    .astype(int)
)

model_df["n_failed_6m"] = (
    model_df["n_failed_6m"]
    .fillna(0)
    .astype(int)
)


# =====================================================
# FEATURE VALIDATION
# =====================================================
# Reference:
# Missing recency_days = 76
# =====================================================

print("\n=== FEATURE VALIDATION ===")

missing_recency = (
    model_df["recency_days"]
    .isna()
    .sum()
)

print("Missing recency_days:", missing_recency)


# =====================================================
# PART B - TASK 2(b)
# TRAIN / VALIDATION / TEST SPLIT
# =====================================================
# Create stratified 60/20/20 split using random_state=42.
#
# Reference:
# Train Rows      = 1440
# Validation Rows = 480
# Test Rows       = 480
#
# Train Churners      = 308
# Validation Churners = 103
# Test Churners       = 103
# =====================================================

y = model_df["churned"]

X = model_df.drop(
    columns=["churned"]
)

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    stratify=y_temp,
    random_state=42
)


# =====================================================
# SPLIT VALIDATION
# =====================================================

print("\n=== SPLIT VALIDATION ===")

print("Train rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))

print("\nTrain churners:", y_train.sum())
print("Validation churners:", y_val.sum())
print("Test churners:", y_test.sum())


# =====================================================
# PART B - TASK 2(c)
# LEAKAGE EXPERIMENT
# =====================================================
# Create baseline feature groups.
#
# Leakage Columns:
# - closure_request_logged
# - next_cycle_recharge_inr
#
# Compare model performance:
# WITH leakage
# WITHOUT leakage
# =====================================================

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

# Leakage features (must not be used in final model)
leakage_numeric = [
    "next_cycle_recharge_inr"
]

leakage_categorical = [
    "closure_request_logged"
]

# Preprocessor without leakage
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "cat",
            Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent",
                        ),
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        ),
                    ),
                ]
            ),
            categorical_features,
        ),
    ]
)

# Dataset without leakage
X_no_leak = model_df[
    numeric_features
    + categorical_features
]

# Dataset with leakage
X_with_leak = model_df[
    numeric_features
    + categorical_features
    + leakage_numeric
    + leakage_categorical
]

# Split leakage dataset
X_with_leak_train, X_with_leak_test, y_with_leak_train, y_with_leak_test = train_test_split(
    X_with_leak,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

X_with_leak_train, X_with_leak_val, y_with_leak_train, y_with_leak_val = train_test_split(
    X_with_leak_train,
    y_with_leak_train,
    test_size=0.25,
    stratify=y_with_leak_train,
    random_state=42
)

# Preprocessor including leakage fields
preprocessor_with_leak = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_features + leakage_numeric,
        ),
        (
            "cat",
            Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent"
                        ),
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        ),
                    ),
                ]
            ),
            categorical_features + leakage_categorical
        ),
    ]
)

# Train Random Forest WITH leakage
rf_with_leak = Pipeline(
    [
        ("preprocessor", preprocessor_with_leak),
        (
            "model",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),
        ),
    ]
)

rf_with_leak.fit(
    X_with_leak_train,
    y_with_leak_train
)

y_pred_leak = rf_with_leak.predict(
    X_with_leak_val
)

accuracy_leak = accuracy_score(
    y_with_leak_val,
    y_pred_leak
)

f1_leak = f1_score(
    y_with_leak_val,
    y_pred_leak
)

# Create equivalent split without leakage
X_no_leak_train, X_no_leak_test, y_no_leak_train, y_no_leak_test = train_test_split(
    X_no_leak,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

X_no_leak_train, X_no_leak_val, y_no_leak_train, y_no_leak_val = train_test_split(
    X_no_leak_train,
    y_no_leak_train,
    test_size=0.25,
    stratify=y_no_leak_train,
    random_state=42
)

# Train Random Forest WITHOUT leakage
rf_no_leak = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),
        ),
    ]
)

rf_no_leak.fit(
    X_no_leak_train,
    y_no_leak_train
)

y_pred_no_leak = rf_no_leak.predict(
    X_no_leak_val
)

accuracy_no_leak = accuracy_score(
    y_no_leak_val,
    y_pred_no_leak
)

f1_no_leak = f1_score(
    y_no_leak_val,
    y_pred_no_leak
)


# =====================================================
# LEAKAGE EXPERIMENT RESULTS
# =====================================================
# Reference:
# WITH LEAKAGE
# Accuracy = 0.983
# F1       = 0.961
#
# WITHOUT LEAKAGE
# Accuracy ≈ 0.82
# F1 ≈ 0.51
# =====================================================

print("\n=== LEAKAGE EXPERIMENT ===")

print("\nWITH LEAKAGE")

print(
    "Accuracy:",
    round(accuracy_leak, 3)
)

print(
    "F1:",
    round(f1_leak, 3)
)

print("\nWITHOUT LEAKAGE")

print(
    "Accuracy:",
    round(accuracy_no_leak, 3)
)

print(
    "F1:",
    round(f1_no_leak, 3)
)


# =====================================================
# PART B - TASK 3
# PREPROCESS WITHOUT LEAKAGE
# =====================================================
# Build final preprocessing pipeline.
#
# Numeric:
# - Median Imputer
# - StandardScaler
#
# Categorical:
# - Most Frequent Imputer
# - OneHotEncoder
#
# Fit ONLY on training data.
# =====================================================

# Final modeling features
final_features = (
    numeric_features
    + categorical_features
)

X = model_df[final_features]
y = model_df["churned"]

# Final preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        ),
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    ),
                ]
            ),
            numeric_features,
        ),
        (
            "cat",
            Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent"
                        ),
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        ),
                    ),
                ]
            ),
            categorical_features,
        ),
    ]
)

# Fit only on training data
X_train_transformed = (
    preprocessor.fit_transform(
        X_train
    )
)

X_val_transformed = (
    preprocessor.transform(
        X_val
    )
)

X_test_transformed = (
    preprocessor.transform(
        X_test
    )
)

# Output feature count after preprocessing
output_columns = (
    len(
        preprocessor.get_feature_names_out()
    )
)

# =====================================================
# PREPROCESSING VALIDATION
# =====================================================
# Reference:
# Output columns = 31
# Median age = 38.0
# Train tenure mean = 22.65
# Full-data tenure mean = 22.46
# Remaining missing values = 0
# =====================================================

print(
    "\n=== PREPROCESSING VALIDATION ==="
)

print(
    "Output columns:",
    output_columns
)

median_age = (
    preprocessor
    .named_transformers_["num"]
    .named_steps["imputer"]
    .statistics_[1]
)

print(
    "Median age learned:",
    median_age
)

train_tenure_mean = (
    preprocessor
    .named_transformers_["num"]
    .named_steps["scaler"]
    .mean_[0]
)

full_data_tenure_mean = (
    model_df["tenure_months"]
    .mean()
)

print(
    "Scaler tenure mean:",
    round(train_tenure_mean, 2)
)

print(
    "Full-data tenure mean:",
    round(full_data_tenure_mean, 2)
)

remaining_missing = np.isnan(
    X_train_transformed
).sum()

print(
    "Remaining missing values:",
    remaining_missing
)

# =====================================================
# PART B - TASK 4
# BASELINE, SIMPLE MODELS, AND OVERFITTING
# =====================================================
# Compare:
# 1. Baseline (Majority Class)
# 2. Logistic Regression
# 3. Decision Tree
# 4. Random Forest
#
# Report:
# - Train Accuracy
# - Validation Accuracy
# - Train F1
# - Validation F1
# =====================================================

# =====================================================
# MODEL EVALUATION HELPER
# =====================================================
# Fits a model and returns:
# - Train Accuracy
# - Validation Accuracy
# - Train F1
# - Validation F1
# =====================================================

def evaluate_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
):
    model.fit(
        X_train,
        y_train
    )

    train_predictions = model.predict(X_train)
    validation_predictions = model.predict(X_val)

    return {
        "train_accuracy": accuracy_score(y_train,train_predictions),
        "validation_accuracy": accuracy_score(y_val, validation_predictions),
        "train_f1": f1_score(y_train,train_predictions),
        "validation_f1": f1_score(y_val, validation_predictions),
    }

# =====================================================
# BASELINE MODEL
# =====================================================
# Always predicts the most common class.
# Used as the minimum benchmark.
# =====================================================

baseline_model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "model",
            DummyClassifier(
                strategy="most_frequent"
            ),
        ),
    ]
)

baseline_results = evaluate_model(
    baseline_model,
    X_train,
    y_train,
    X_val,
    y_val
)

# =====================================================
# LOGISTIC REGRESSION
# =====================================================
# Linear baseline classifier.
# Usually performs well on structured business data.
# =====================================================

logistic_model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ]
)

logistic_results = evaluate_model(
    logistic_model,
    X_train,
    y_train,
    X_val,
    y_val,
)

# =====================================================
# DECISION TREE
# =====================================================
# Easy to interpret.
# Often overfits when depth is unrestricted.
# =====================================================

decision_tree_model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "model",
            DecisionTreeClassifier(
                random_state=42
            ),
        ),
    ]
)

decision_tree_results = evaluate_model(
    decision_tree_model,
    X_train,
    y_train,
    X_val,
    y_val,
)

# =====================================================
# RANDOM FOREST
# =====================================================
# Ensemble of decision trees.
# Strong benchmark for classification tasks.
# =====================================================

random_forest_model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestClassifier(
                random_state=42
            ),
        ),
    ]
)

random_forest_results = evaluate_model(
    random_forest_model,
    X_train,
    y_train,
    X_val,
    y_val,
)

# =====================================================
# MODEL COMPARISON TABLE
# =====================================================
# Compare model performance on:
# - Train Data
# - Validation Data
# =====================================================

model_results = pd.DataFrame(
    {
        "Baseline": baseline_results,
        "LogisticRegression": logistic_results,
        "DecisionTree": decision_tree_results,
        "RandomForest": random_forest_results
    }
).T

# =====================================================
# TASK 4 VALIDATION OUTPUT
# =====================================================
# Used to compare:
# - Accuracy
# - F1 Score
#
# Also used later to discuss:
# - Model quality
# - Overfitting
# =====================================================

print(
    "\n=== MODEL COMPARISON ==="
)

print(
    model_results.round(3)
)

# =====================================================
# PART B - TASK 5
# HYPERPARAMETER TUNING WITH GRIDSEARCHCV
# =====================================================
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
)

# =====================================================
# STRATIFIED CROSS VALIDATION
# =====================================================
# Preserve churn ratio across folds.
# Required by assignment:
#
# StratifiedKFold(
#     n_splits=5,
#     shuffle=True,
#     random_state=42
# )
# =====================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# =====================================================
# LOGISTIC REGRESSION GRID SEARCH
# =====================================================

logistic_pipeline = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ]
)
logistic_grid = {
    "model__C": [0.1, 1, 10]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

logistic_search.fit(
    X_train,
    y_train
)

print("\n=== LOGISTIC REGRESSION GRID SEARCH ===")
print(
    "Best Parameters:",
    logistic_search.best_params_
)

print(
    "Best CV F1:",
    round(logistic_search.best_score_, 3)
)

# =====================================================
# DECISION TREE GRID SEARCH
# =====================================================

tree_pipeline = Pipeline(
    [
        ("preprocessor",preprocessor),
        (
            "model",
            DecisionTreeClassifier(
                random_state=42
            ),
        ),
    ]
)

tree_grid = {
    "model__max_depth": [3, 5, 7, None],
    "model__min_samples_leaf": [1, 5, 10]
}

tree_search = GridSearchCV(
    estimator=tree_pipeline,
    param_grid=tree_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

tree_search.fit(
    X_train,
    y_train
)

print("\n=== DECISION TREE GRID SEARCH ===")
print(
    "Best Parameters:",
    tree_search.best_params_
)

print(
    "Best CV F1:",
    round(tree_search.best_score_, 3)
)

# =====================================================
# RANDOM FOREST GRID SEARCH
# =====================================================

forest_pipeline = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestClassifier(
                random_state=42
            ),
        ),
    ]
)

forest_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_leaf": [1, 5]
}

forest_search = GridSearchCV(
    estimator=forest_pipeline,
    param_grid=forest_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

forest_search.fit(
    X_train,
    y_train
)

print("\n=== RANDOM FOREST GRID SEARCH ===")
print(
    "Best Parameters:",
    forest_search.best_params_
)

print(
    "Best CV F1:",
    round(forest_search.best_score_, 3)
)

# =====================================================
# CROSS VALIDATION COMPARISON
# =====================================================

cv_results = pd.DataFrame(
    {
        "Model": [
            "LogisticRegression",
            "DecisionTree",
            "RandomForest",
        ],
        "BestCVF1": [
            logistic_search.best_score_,
            tree_search.best_score_,
            forest_search.best_score_,
        ],
    }
)

print("\n=== MODEL SELECTION ===")
print(
    cv_results.sort_values(
        "BestCVF1",
        ascending=False
    ).round(3)
)

# =====================================================
# SELECT BEST MODEL BASED ON CV F1
# =====================================================

search_results = {
    "LogisticRegression": logistic_search,
    "DecisionTree": tree_search,
    "RandomForest": forest_search,
}

best_model_name = max(
    search_results,
    key=lambda model: search_results[model].best_score_
)

best_model = search_results[
    best_model_name
].best_estimator_

print("\nSelected Final Model:")
print(best_model_name)

# =====================================================
# PART B - TASK 6
# THRESHOLD OPTIMIZATION & FINAL EVALUATION
# =====================================================
# Use probability scores from the selected model.
#
# Evaluate multiple thresholds.
# Select threshold using validation F1.
#
# Business Costs:
# False Negative = INR 1200
# False Positive = INR 300
#
# Final evaluation must be performed once on
# the untouched test set.
# =====================================================

import os
from sklearn.metrics import (
    precision_score,
    recall_score,
    confusion_matrix,
)

# =====================================================
# VALIDATION PROBABILITIES
# =====================================================

validation_probabilities = (
    best_model.predict_proba(X_val)
)[:,1]

# =====================================================
# THRESHOLD SEARCH
# =====================================================

threshold_results = []

for threshold in np.arange(
    0.10,
    0.91,
    0.05
):
    predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    f1 = f1_score(
        y_val,
        predictions
    )

    threshold_results.append(
        {
            "threshold":threshold,
            "f1":f1,
        }
    )

threshold_results = pd.DataFrame(
    threshold_results
)

best_threshold_row = (
    threshold_results
    .sort_values(
        "f1",
        ascending=False
    )
    .iloc[0]
)

best_threshold = (
    best_threshold_row["threshold"]
)

best_validation_f1 = (
    best_threshold_row["f1"]
)

print(
    "\n=== THRESHOLD OPTIMIZATION ==="
)

print(
    "Best Threshold:",
    round(best_threshold, 2)
)

print(
    "Best Validation F1:",
    round(best_validation_f1, 3)
)

test_probabilities = (
    best_model.predict_proba(X_test)
)[:,1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions
)

test_recall = recall_score(
    y_test,
    test_predictions
)

test_f1 = f1_score(
    y_test,
    test_predictions
)

tn,fp,fn,tp = confusion_matrix(
    y_test,
    test_predictions
).ravel()

business_cost = (
    (fn * 1200)
    +
    (fp * 300)
)

print(
    "\n=== FINAL TEST EVALUATION ==="
)

print(
    "Accuracy:",
    round(test_accuracy, 3)
)

print(
    "Precision:",
    round(test_precision, 3)
)

print(
    "Recall:",
    round(test_recall, 3)
)

print(
    "F1:",
    round(test_f1, 3)
)

print(
    "\nConfusion Matrix"
)

print(
    f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"
)

print(
    "\nBusiness Cost (INR):",
    business_cost
)

os.makedirs(
    "outputs",
    exist_ok=True
)

test_scores = pd.DataFrame(
    {
        "metric": [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "business_cost",
        ],
        "value": [
            test_accuracy,
            test_precision,
            test_recall,
            test_f1,
            business_cost,
        ],
    }
)

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)
print(
    "\nSaved: outputs/test_scores.csv"
)

# =====================================================
# PART B - TASK 7
# EXPLAIN, PERSIST AND SCORE
# =====================================================

import joblib

# =====================================================
# COMBINE TRAIN + VALIDATION DATA
# =====================================================

X_train_final = pd.concat(
    [X_train,X_val],
    axis=0
)

y_train_final = pd.concat(
    [y_train,y_val],
    axis=0
)

# =====================================================
# FINAL LOGISTIC REGRESSION MODEL
# =====================================================

final_model = Pipeline(
    [
        ("preprocessor",preprocessor),
        (
            "model",
            LogisticRegression(
                C=10,
                max_iter=1000,
                random_state=42
            ),
        ),
    ]
)

final_model.fit(
    X_train_final,
    y_train_final
)

# =====================================================
# SAVE FINAL MODEL
# =====================================================

joblib.dump(
    {
        "model": final_model,
        "threshold":best_threshold,
    },
    "outputs/churn_model.joblib"
)
print(
    "\nSaved: outputs/churn_model.joblib"
)

feature_names = (
    final_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = (
    final_model
    .named_steps["model"]
    .coef_[0]
)

coefficient_df = pd.DataFrame(
    {
        "feature": feature_names,
        "coefficient": coefficients,
    }
)

top_positive = (
    coefficient_df
    .sort_values(
        "coefficient",
        ascending=False
    )
    .head(10)
)

top_negative = (
    coefficient_df
    .sort_values(
        "coefficient"
    )
    .head(10)
)

# =====================================================
# MODEL INTERPRETATION
# =====================================================

print(
    "\n=== TOP FEATURES INCREASING CHURN ==="
)

print(
    top_positive
)

print(
    "\n=== TOP FEATURES REDUCING CHURN ==="
)

print(
    top_negative
)

print(
    "\n=== PART B DELIVERABLES ==="
)

print(
    "Model Artifact: outputs/churn_model.joblib"
)

print(
    "Metrics File: outputs/test_scores.csv"
)

# =====================================================
# PART C - TASK 1
# SUBSCRIBER SEGMENTATION
# =====================================================

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =====================================================
# CLUSTERING FEATURES
# =====================================================
# Assignment specified features only.
# =====================================================

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

cluster_df = (
    subscribers[
        [
            "tenure_months",
            "hours_watched_per_week",
            "monthly_recharge_inr",
        ]
    ]
    .copy()
)

cluster_scaler = StandardScaler()
cluster_scaled = (
    cluster_scaler.fit_transform(
        cluster_df
    )
)

# =====================================================
# SILHOUETTE ANALYSIS
# =====================================================

silhouette_results = []

for k in range(2,9):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(
        cluster_scaled
    )

    silhouette = silhouette_score(
        cluster_scaled,
        labels
    )

    silhouette_results.append(
        {
            "k":k,
            "inertia": kmeans.inertia_,
            "silhouette": silhouette,
        }
    )

silhouette_df = pd.DataFrame(
    silhouette_results
)

print(
    "\n=== SILHOUETTE SCORES ==="
)

print(
    silhouette_df.round(3)
)

# =====================================================
# PART C - TASK 2
# PROFILE, NAME AND ASSIGN SEGMENTS
# =====================================================
# Final choice:
# K = 4
#
# Reason:
# - Selected from {3,4,5}
# - Good elbow improvement
# - Strong business interpretability
# =====================================================

final_kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

segment_labels = final_kmeans.fit_predict(
    cluster_scaled
)

# =====================================================
# ASSIGN CLUSTER LABELS
# =====================================================
segment_df = subscribers.copy()
segment_df["segment_id"] = (
    segment_labels
)

# =====================================================
# SEGMENT PROFILING
# =====================================================

segment_profile = (
    segment_df
    .groupby("segment_id")
    .agg(
        segment_size=(
            "subscriber_id",
            "count"
        ),
        mean_hours = (
            "hours_watched_per_week",
            "mean"
        ),
        mean_monthly_recharge = (
            "monthly_recharge_inr",
            "mean"
        ),
        churn_rate = (
            "churned",
            "mean"
        ),
    )
    .reset_index()
)

segment_profile["churn_rate"] = (
    segment_profile["churn_rate"] * 100
)

print(
    "\n=== SEGMENT PROFILE ==="
)

print(
    segment_profile.round(2)
)

# =====================================================
# SEGMENT NAMING
# =====================================================

segment_name_map = {
    0: "Value Viewers",
    1: "Mainstream Loyalists",
    2: "Premium",
    3: "At-Risk",
}

segment_action_map = {
    0: "Upsell add-on packs and HD upgrades.",
    1: "Reward loyalty with retention offers.",
    2: "Protect with premium bundled services.",
    3: "Immediate retention outreach.",
}

segment_profile["segment_name"] = (
    segment_profile["segment_id"]
    .map(segment_name_map)
)

segment_profile["recommended_action"] = (
    segment_profile["segment_id"]
    .map(segment_action_map)
)

print(
    "\n=== BUSINESS SEGMENTS ==="
)

print(
    segment_profile[
        [
            "segment_id",
            "segment_name",
            "segment_size",
            "mean_monthly_recharge",
            "churn_rate",
            "recommended_action",
        ]
    ]
)

segment_df["segment_name"] = (
    segment_df["segment_id"]
    .map(segment_name_map)
)

segment_output = segment_df[
    [
        "subscriber_id",
        "segment_id",
        "segment_name",
    ]
]

segment_output.to_csv(
    "outputs/segments.csv",
    index=False
)

print(
    "\nSaved: outputs/segments.csv"
)

# =====================================================
# NEW SUBSCRIBER ASSIGNMENT
# =====================================================
# Required by assignment.
#
# New Subscriber:
# tenure_months = 4
# hours_watched_per_week = 15
# monthly_recharge_inr = 520
# =====================================================

new_subscriber = pd.DataFrame(
    {
        "tenure_months": [4],
        "hours_watched_per_week": [15],
        "monthly_recharge_inr": [520],
    }
)

new_scaled = cluster_scaler.transform(
    new_subscriber
)

# =====================================================
# MANUAL DISTANCE CALCULATION
# =====================================================

distances = np.linalg.norm(
    final_kmeans.cluster_centers_
    - new_scaled,
    axis=1
)

distance_df = pd.DataFrame(
    {
        "segment_id": range(
            len(distances)
        ),
        "distance": distances
    }
).sort_values("distance")

predicted_segment = (
    final_kmeans.predict(
        new_scaled
    )[0]
)

print(
    "\n=== NEW SUBSCRIBER ASSIGNMENT ==="
)

print(
    distance_df.round(3)
)

print(
    "\nNearest Segment:",
    distance_df.iloc[0]["segment_id"]
)

print(
    "KMeans Predict Segment:",
    predicted_segment
)

# =====================================================
# PART C - TASK 3(a)
# CORRELATION ANALYSIS
# =====================================================

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

correlation_matrix = (
    subscribers[
        correlation_features
    ].corr()
)

print(
    "\n=== CORRELATION MATRIX ==="
)

print(
    correlation_matrix.round(3)
)

print(
    "\n=== HIGH CORRELATION PAIRS (> 0.90) ==="
)

for i in range(
    len(correlation_features)
):
    for j in range(
        i + 1,
        len(correlation_features)
    ):
        feature_1 = correlation_features[i]
        feature_2 = correlation_features[j]

        correlation_value = (
            correlation_matrix.loc[
                feature_1,
                feature_2
            ]
        )

        if abs(correlation_value) > 0.90:
            print(
                f"{feature_1}"
                f" <-> "
                f"{feature_2}"
                f" = "
                f"{correlation_value:.3f}"
            )

# =====================================================
# PART C - TASK 3(b)
# SPEND PREDICTION
# =====================================================

non_churned = (
    subscribers[
        subscribers["churned"] == 0
    ]
    .copy()
)

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

X_spend = non_churned[
    spend_features
]

y_spend = non_churned[
    "next_cycle_recharge_inr"
]

X_train_spend, X_test_spend, y_train_spend, y_test_spend = train_test_split(
    X_spend,
    y_spend,
    test_size=0.2,
    random_state=42
)

print(
    "\n=== SPEND MODEL SPLIT ==="
)

print(
    "Train Rows:",
    len(X_train_spend)
)

print(
    "Test Rows:",
    len(X_test_spend)
)

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error,  mean_squared_error

# =====================================================
# LINEAR REGRESSION
# =====================================================

linear_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]
)

linear_pipeline.fit(
    X_train_spend,
    y_train_spend
)

linear_predictions = (
    linear_pipeline.predict(
        X_test_spend
    )
)

# =====================================================
# RIDGE REGRESSION
# =====================================================

ridge_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("model", Ridge()),
    ]
)

alpha_grid = {
    "model__alpha": [
        0.001,0.01,0.1,0.5,1,2,3,10,30,100,
    ]
}

ridge_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=alpha_grid,
    scoring="r2",
    cv=5,
    n_jobs=-1,
)

ridge_search.fit(
    X_train_spend,
    y_train_spend
)

ridge_predictions = (
    ridge_search.predict(
        X_test_spend
    )
)

# =====================================================
# LASSO REGRESSION
# =====================================================

lasso_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "model",
            Lasso(
                max_iter=10000
            ),
        ),
    ]
)

lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid=alpha_grid,
    scoring="r2",
    cv=5,n_jobs=-1,
)

lasso_search.fit(
    X_train_spend,
    y_train_spend
)

lasso_predictions = (
    lasso_search.predict(
        X_test_spend
    )
)

def regression_metrics(
        y_true,
        y_pred
):
    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    return {
        "R2": r2_score(
            y_true,
            y_pred
        ),
        "MAE": mean_absolute_error(
            y_true,
            y_pred
        ),
        "RMSE": rmse
    }

linear_results = regression_metrics(
    y_test_spend,
    linear_predictions
)
ridge_results = regression_metrics(
    y_test_spend,
    ridge_predictions
)

lasso_results = regression_metrics(
    y_test_spend,
    lasso_predictions
)

print(
    "\n=== SPEND MODEL RESULTS ==="
)

print(
    "\nLinear Regression"
)

print(
    pd.Series(
        linear_results
    ).round(3)
)

print(
    "\nRidge"
)
print(
    "Best Alpha:",
    ridge_search.best_params_[
        "model__alpha"
    ]
)

print(
    "CV R2:",
    round(
        ridge_search.best_score_,
        3
    )
)

print(
    pd.Series(
        ridge_results
    ).round(3)
)

print(
    "\nLasso"
)
print(
    "Best Alpha:",
    lasso_search.best_params_[
        "model__alpha"
    ]
)

print(
    "CV R2:",
    round(
        lasso_search.best_score_,
        3
    )
)

print(
    pd.Series(
        lasso_results
    ).round(3)
)

# =====================================================
# PART C - TASK 3(c)
# LASSO FEATURE ELIMINATION
# =====================================================

lasso_coefficients = (
    lasso_search
    .best_estimator_
    .named_steps["model"]
    .coef_
)

lasso_coefficient_df = pd.DataFrame(
    {
        "feature": spend_features,
        "coefficient": lasso_coefficients,
    }
)

zero_coefficients = (
    lasso_coefficient_df[
        lasso_coefficient_df[
            "coefficient"
        ] == 0
    ]
)

print(
    "\n=== LASSO FEATURE ELIMINATION ==="
)

print(
    zero_coefficients
)

# =====================================================
# PART C - TASK 3(d)
# COEFFICIENT STABILITY EXPERIMENT
# =====================================================

linear_hours_coefficients = []

ridge_hours_coefficients = []

for k in range(5):
    sample_X = (
        X_train_spend.sample(
            frac=0.8,
            random_state=k
        )
    )
    sample_y = y_train_spend.loc[
        sample_X.index
    ]

    linear_stability_pipeline = Pipeline(
        [
            ("scaler",StandardScaler()),
            ("model",LinearRegression()),
        ]
    )

    linear_stability_pipeline.fit(
        sample_X,
        sample_y
    )

    linear_coefficients = (
        linear_stability_pipeline
        .named_steps["model"]
        .coef_
    )

    hours_index = spend_features.index(
        "hours_watched_per_week"
    )

    linear_hours_coefficients.append(
        linear_coefficients[
            hours_index
        ]
    )

    ridge_stability_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                Ridge(alpha=30)
            ),
        ]
    )

    ridge_stability_pipeline.fit(
        sample_X,
        sample_y
    )

    ridge_coefficients = (
        ridge_stability_pipeline
        .named_steps["model"]
        .coef_
    )

    ridge_hours_coefficients.append(
        ridge_coefficients[
            hours_index
        ]
    )

linear_std = np.std(
    linear_hours_coefficients,
    ddof=0
)

ridge_std = np.std(
    ridge_hours_coefficients,
    ddof=0
)

print(
    "\n=== STABILITY EXPERIMENT ==="
)

print(
    "Linear Regression Std:",
    round(linear_std, 3)
)

print(
    "Ridge(alpha=30) Std:",
    round(ridge_std, 3)
)

# =====================================================
# PART C - TASK 4
# REVENUE AT RISK
# =====================================================

modeling_base = model_df.copy()

subscriber_ids = modeling_base[
    "subscriber_id"
]

risk_features = (
    numeric_features
    + categorical_features
)

X_risk = modeling_base[
    risk_features
]

y_risk = modeling_base[
    "churned"
]

X_temp_risk, X_test_risk, y_temp_risk, y_test_risk, id_temp, id_test = train_test_split(
    X_risk,
    y_risk,
    subscriber_ids,
    test_size=0.2,
    stratify=y_risk,
    random_state=42
)

churn_probabilities = (
    final_model.predict_proba(
        X_test_risk
    )[:, 1]
)

spend_prediction_df = subscribers[
    [
        "subscriber_id",
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
]

test_spend_df = pd.DataFrame(
    {"subscriber_id": id_test.values}
).merge(
    spend_prediction_df,
    on="subscriber_id",
    how="left"
)

predicted_next_recharge = (
    ridge_search.best_estimator_
    .predict(
        test_spend_df[
            spend_features
        ]
    )
)

priority_df = pd.DataFrame(
    {
        "subscriber_id": id_test.values,
        "churn_probability": churn_probabilities,
        "predicted_next_recharge_inr": predicted_next_recharge,
        "churned": y_test_risk.values,
    }
)

priority_df = priority_df.merge(
    segment_output,
    on="subscriber_id",
    how="left"
)

priority_df[
    "revenue_at_risk_inr"
] = (
    priority_df[
        "churn_probability"
    ]
    *
    priority_df[
        "predicted_next_recharge_inr"
    ]
)

priority_df = (
    priority_df
    .sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )
)
top_15_priority = (
    priority_df
    .head(15)
)

top_15_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
].to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print(
    "\nSaved: outputs/retention_priority.csv"
)

risk_sum = (
    top_15_priority[
        "revenue_at_risk_inr"
    ]
    .sum()
)

actual_churners = (
    top_15_priority[
        "churned"
    ]
    .sum()
)

print(
    "\n=== REVENUE AT RISK ==="
)

print(
    "Top 15 Revenue At Risk:",
    round(risk_sum, 2)
)

print(
    "Churners In Top 15:",
    int(actual_churners)
)
