# Tata Play Subscriber Retention & Support Copilot

## Overview

This project implements an end-to-end Subscriber Retention & Support Copilot that combines data engineering, machine learning, customer segmentation, revenue-at-risk modeling, retrieval-augmented generation (RAG), and LLM-powered support workflows.

Business objectives:

1. Clean and validate messy subscriber and recharge exports.
2. Predict subscriber churn with leakage-free machine learning pipelines.
3. Quantify revenue at risk using churn probabilities and spend prediction.
4. Automate support workflows using ticket classification, structured extraction, policy retrieval, and retention brief generation.

The project is implemented in four connected stages (Parts A–D). Outputs from each stage are consumed by downstream stages.

---

## Reproduce

```bash
python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

python generate_data.py

python scripts/audit_raw_tables.py
python scripts/clean_data.py
python scripts/build_database.py
python scripts/run_queries.py

python scripts/train_churn_model.py

python -m services.ticket_classifier
python -m services.ticket_extractor
python -m services.rag_assistant
python -m services.copilot
```

Generated outputs:

```text
data/clean/subscribers.csv
data/clean/recharges.csv
data/clean/plans.csv

data/tataplay.db

outputs/churn_model.joblib
outputs/test_scores.csv
outputs/segments.csv
outputs/retention_priority.csv
outputs/ticket_classification.csv
outputs/ticket_extractions.jsonl
outputs/rag_eval.csv
outputs/retention_briefs.jsonl
```

---

# Part A

## Raw Audit

### Subscribers

| Metric | Value |
|----------|----------|
| Rows | 2415 |
| Duplicate Rows | 15 |
| Distinct subscriber_id | 2400 |
| Blank age | 99 |
| Age outside 10–100 | 6 |
| Blank payment_mode | 116 |
| Distinct raw city spellings | 22 |
| Distinct auto_renew spellings | 6 |
| Blank next_cycle_recharge_inr | 516 |

### Recharges

| Metric | Value |
|----------|----------|
| Rows | 13055 |
| Duplicate Rows | 60 |
| Distinct recharge_id | 12995 |
| Non-numeric amount_inr | 366 |
| Distinct status spellings | 6 |
| Unknown subscriber_id rows | 10 |

No missing values were filled in Part A. Imputation was intentionally deferred to Part B to avoid data leakage from validation/test data.

## Subscriber Cleaning

Rules:

- Removed exact duplicates.
- Standardized city names.
- Standardized auto_renew to Yes/No.
- Converted ages outside 10–100 to missing.

### Final City Distribution

| City | Count |
|------|------:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

### Auto Renew

| Value | Count |
|------|------:|
| No | 1355 |
| Yes | 1045 |

### Validation

| Metric | Value |
|------|------:|
| Subscribers after cleaning | 2400 |
| Missing age | 104 |
| Missing payment_mode | 114 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

## Recharge Cleaning

| Metric | Value |
|------|------:|
| Rows after duplicate removal | 12995 |
| Rows after orphan removal | 12985 |
| Amounts rebuilt | 364 |
| Remaining invalid amounts | 0 |
| Successful recharge amount | ₹6,457,573 |

Status distribution:

| Status | Count |
|------|------:|
| success | 11442 |
| failed | 1422 |
| pending | 121 |

## SQL Queries

### Q1 Revenue by Plan

| Plan | Revenue | Avg Recharge | Subscribers |
|------|---------:|-------------:|------------:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

### Q2 Never Successfully Recharged

- Subscribers: 76
- Tenure = 0: 68

A LEFT JOIN preserves subscribers with no successful recharge. An INNER JOIN would silently exclude them because no matching recharge record exists.

### Q3 Ranking Within City

Subscribers with RANK() = 1:

- Bengaluru: 10
- Chennai: 10
- Delhi: 5
- Hyderabad: 5
- Kolkata: 2
- Mumbai: 6
- Pune: 4

For selecting a single top spender per city, ROW_NUMBER() is preferred because it guarantees exactly one row per city.

### Q4 Running Total

- Subscriber: TP00010
- Successful recharges: 5
- Final running total: ₹2,490

---

# Part B

## Problem Framing

Target variable: `churned`

- Decision: determine which subscribers should receive retention intervention.
- Owner: retention desk.
- Action: proactive outreach before cancellation.
- Target type: binary classification.
- False negative cost: ₹1,200.
- False positive cost: ₹300.

Class balance:

- Churned: 514
- Total: 2400
- Rate: 21.42%

## Feature Engineering

Recharge features:

- n_success_6m
- n_failed_6m
- recency_days

Missing recency_days: 76

## Data Split

| Dataset | Rows | Churners |
|---------|-----:|----------:|
| Train | 1440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Train data was used for fitting. Validation data was used for tuning and threshold selection. Test data was used once for final evaluation.

## Leakage Experiment

### With Leakage

- Accuracy: 0.983
- F1: 0.961

### Without Leakage

- Accuracy: 0.823
- F1: 0.509

The leakage columns contain information unavailable at prediction time and therefore cannot be used in a deployable model.

## Preprocessing

- Output columns: 31
- Median age learned: 38.0
- Train tenure mean: 22.65
- Full-data tenure mean: 22.46
- Remaining missing values after transform: 0

## Model Comparison

| Model | Train Accuracy | Validation F1 |
|---------|---------------:|--------------:|
| Baseline | 0.786 | 0.000 |
| Logistic Regression | 0.833 | 0.560 |
| Decision Tree | 1.000 | 0.459 |
| Random Forest | 1.000 | 0.509 |

## Hyperparameter Tuning

### Logistic Regression

- Best C: 10
- Best CV F1: 0.505

### Decision Tree

- Best Parameters: max_depth=None, min_samples_leaf=10
- Best CV F1: 0.496

### Random Forest

- Best Parameters: n_estimators=100, max_depth=None, min_samples_leaf=1
- Best CV F1: 0.456

## Selected Model

Selected model: Logistic Regression

Validation threshold selected: 0.40

### Test Evaluation

Confusion Matrix:

| TN | FP | FN | TP |
|---:|---:|---:|---:|
| 334 | 43 | 40 | 63 |

Metrics:

| Metric | Value |
|---------|-------|
| Accuracy | 0.827 |
| Precision | 0.594 |
| Recall | 0.612 |
| F1 | 0.603 |
| Business Cost | ₹60,900 |

The final model satisfies assignment requirements for recall, F1, and business cost.

## Explainability

Top churn-increasing features:

1. support_calls_90d (+0.941)
2. n_failed_6m (+0.310)
3. recency_days (+0.288)

Top churn-reducing features:

1. auto_renew_Yes (-1.239)
2. city_Kolkata (-0.636)
3. tenure_months (-0.560)

Artifacts:

```text
outputs/churn_model.joblib
outputs/test_scores.csv
```

---

# Part C

## K-Means Clustering

| K | Inertia | Silhouette |
|---:|---------:|-----------:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

Selected K = 4.

## Segment Profiles

| Segment | Size | Mean Hours | Mean Recharge | Churn Rate |
|---------|-----:|-----------:|--------------:|-----------:|
| 0 | 593 | 7.08 | 301.33 | 22.43% |
| 1 | 543 | 22.24 | 559.73 | 13.44% |
| 2 (Premium) | 480 | 33.64 | 942.32 | 10.62% |
| 3 (At-Risk) | 784 | 14.85 | 513.51 | 32.78% |

Cluster IDs are labels only and have no ordinal meaning.

## New Subscriber Assignment

Subscriber:

- tenure = 4
- hours watched = 15
- recharge = ₹520

Distances:

| Segment | Distance |
|---------|---------:|
| 3 | 0.153 |
| 0 | 1.708 |
| 1 | 2.094 |
| 2 | 3.117 |

Nearest cluster = Segment 3.

Manual distance calculation matched `kmeans.predict()`.

## Collinearity Analysis

High-correlation pairs (>0.90):

- hours_watched_per_week ↔ hd_hours_per_week = 0.979
- hours_watched_per_week ↔ sports_hours_per_week = 0.947
- hours_watched_per_week ↔ channels_watched = 0.938
- hd_hours_per_week ↔ sports_hours_per_week = 0.927
- hd_hours_per_week ↔ channels_watched = 0.921

## Spend Modeling

Train/Test Split:

- Train: 1508
- Test: 378

### Linear Regression

- R²: 0.993
- MAE: 20.157
- RMSE: 24.701

### Ridge

- Best Alpha: 0.01
- CV R²: 0.994
- Test R²: 0.993
- MAE: 20.156
- RMSE: 24.701

### Lasso

- Best Alpha: 0.1
- CV R²: 0.994
- Test R²: 0.993
- MAE: 20.113
- RMSE: 24.649

Lasso eliminated:

- tenure_months
- hours_watched_per_week
- channels_watched

## Stability Experiment

- Linear Regression coefficient std: 1.945
- Ridge coefficient std: 0.896

Ridge produced substantially more stable coefficients under multicollinearity.

## Revenue at Risk

- Top-15 total revenue at risk: ₹10,816.99
- Actual churners in top-15: 13

This analysis is based on a test-set population whose outcomes are already known and therefore illustrates methodology rather than forward-looking performance.

---

# Part D

## Reliable LLM Client

Implemented:

- Authorization header construction
- Retry on HTTP 429
- Exponential backoff
- Error handling for 400/401/404
- Finish-reason handling
- Optional live endpoint mode via environment variables

## Ticket Classification

| Prompt | Valid Labels | Correct |
|---------|------------:|--------:|
| Weak | 0 | 0 |
| Zero-shot | 146 | 123 |
| Few-shot | 146 | 142 |

Recovered rate limits:

- Zero-shot: 18
- Few-shot: 18

Few-shot misclassifications:

- T0041
- T0094
- T0110
- T0136

Common theme: each ticket contained multiple customer intents.

## Structured Extraction

### Pydantic Validation Examples

- urgency='3' → converted to integer 3
- urgency=9 → ValidationError
- category='refund' → ValidationError

### Extraction Results

| Outcome | Count |
|---------|------:|
| Valid First Attempt | 118 |
| Retry Recovery | 28 |
| Manual Review | 4 |

Additional metrics:

- wants_refund = True: 31
- subscriber_id = null: 75

Manual-review tickets are routed for human handling.

## Retrieval-Augmented Generation

### Chunking

| Policy File | Chunks |
|------------|-------:|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |

Total chunks: 13

### Retrieval Evaluation

| Metric | Value |
|---------|------:|
| Top-3 Hits | 12/12 |
| Top-1 Hits | 12/12 |
| Keyword Baseline | 9/12 |
| Mean Similarity | 0.514 |
|
Answerable similarity range: 0.334–0.637

Unanswerable similarities:

- 0.069
- -0.047
- 0.295
- 0.304

### Threshold Calibration

Selected threshold: 0.319

Fallback response:

```text
I don't have enough information to answer that.
```

### Grounded Evaluation

- Grounded facts found: 12
- Fallback answers: 4

### Chunk Size Experiment

| Metric | 400/60 | 200/30 |
|---------|--------:|--------:|
| Chunks | 13 | 25 |
| Fact Coverage | 12 | 11 |
| Grounded Facts | 12 | 8 |

Smaller chunks reduced contextual information and degraded answer quality.

## Retention Copilot

Generated validated retention briefs for all 15 prioritized subscribers.

Risk bands:

- High: 15

Recommended actions:

- Auto-renew setup call + grace extension: 3
- Loyalty discount (15%): 6
- Free add-on pack (2 months): 6

Policy source:

- retention_offers_policy.txt

Retention policy rule verified:

| Condition | Action |
|-----------|--------|
| High risk and failed recharges ≥ 3 | Auto-renew setup call and grace extension |
| High risk and tenure ≥ 12 | Loyalty discount 15% |
| High risk otherwise | Free add-on pack for 2 months |
| Medium/Low risk | No retention offer |

All generated briefs passed validation and consistency checks.

---

# Limitations and Next Steps

1. The dataset is synthetic and may not fully reflect real subscriber behavior.
2. Modeling uses a single historical observation window.
3. The project uses a deterministic mock LLM instead of a production hosted model.
4. Revenue-at-risk analysis uses a test set whose outcomes are already known.
5. Retrieval threshold calibration has a narrow separation margin.
6. Segmentation relies on only three behavioral features.
7. Ticket classification is single-label and struggles with multi-intent tickets.
8. Future work could include online scoring, continuous retraining, monitoring, and real-time policy updates.
