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