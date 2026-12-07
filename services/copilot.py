"""
Retention Copilot.

Builds retention briefs for the top-priority subscribers
identified in Part C.

Inputs:
- outputs/churn_model.joblib
- outputs/retention_priority.csv
- outputs/segments.csv
- data/tataplay.db

Assignment Task:
Part D - Task 5
"""

# =====================================================
# IMPORTS
# =====================================================

import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from services.features import build_features
from langchain_core.output_parsers import (
    PydanticOutputParser,
)
from langchain_core.exceptions import (
    OutputParserException,
)

from services.llm_client import call_llm


# =====================================================
# LOAD SAVED CHURN MODEL
# =====================================================
# The saved artifact contains:
# - trained model pipeline
# - optimized churn threshold
# =====================================================

saved_model = joblib.load(
    "outputs/churn_model.joblib"
)

churn_model = saved_model["model"]

threshold = saved_model["threshold"]


# =====================================================
# LOAD RETENTION PRIORITY LIST
# =====================================================
# Output from Part C.
#
# Contains the 15 subscribers with the highest
# revenue-at-risk values.
# =====================================================

priority_df = pd.read_csv(
    "outputs/retention_priority.csv"
)


# =====================================================
# LOAD SEGMENT ASSIGNMENTS
# =====================================================
# Produced in Part C clustering.
#
# Required for retention brief generation.
# =====================================================

segments_df = pd.read_csv(
    "outputs/segments.csv"
)


# =====================================================
# SQLITE CONNECTION
# =====================================================
# Read subscriber and recharge information directly
# from the SQLite database created in Part A.
# =====================================================

conn = sqlite3.connect(
    "data/tataplay.db"
)


# =====================================================
# INPUT VALIDATION
# =====================================================
# Verify that all required sources have been loaded
# successfully before generating retention briefs.
# =====================================================

print(
    "\n=== COPILOT INPUTS ==="
)

print(
    "Priority Subscribers:",
    len(priority_df)
)

print(
    "Segments:",
    len(segments_df)
)

print(
    "Threshold:",
    threshold
)

# =====================================================
# LOAD SOURCE TABLES FROM SQLITE
# =====================================================
# Read subscribers and recharge history from the
# SQLite database so that Part B features can be
# rebuilt exactly as they were during training.
# =====================================================

subscribers_df = pd.read_sql(
    """
    SELECT *
    FROM subscribers
    """,
    conn,
)

recharges_df = pd.read_sql(
    """
    SELECT *
    FROM recharges
    """,
    conn,
)

print(
    "\n=== SQLITE DATA ==="
)

print(
    "Subscribers:",
    len(subscribers_df)
)

print(
    "Recharges:",
    len(recharges_df)
)

# =====================================================
# REBUILD PART B FEATURES
# =====================================================
# Generate the exact feature set used during model
# training so that subscribers can be re-scored
# consistently with Part B.
# =====================================================

model_df = build_features(
    subscribers_df,
    recharges_df,
)

print(
    "\n=== FEATURE DATA ==="
)

print(
    "Rows:",
    len(model_df)
)

print(
    "Columns:",
    len(model_df.columns)
)

# =====================================================
# PRIORITY SUBSCRIBERS
# =====================================================
# Part C produced the top 15 subscribers ranked by
# revenue at risk. These subscribers will receive
# retention briefs.
# =====================================================

priority_ids = (
    priority_df["subscriber_id"]
    .tolist()
)

print(
    "\n=== PRIORITY LIST ==="
)

print(
    "Subscribers:",
    len(priority_ids)
)

print(
    "First Subscriber:",
    priority_ids[0]
)

# =====================================================
# PRIORITY SEGMENT LOOKUP
# =====================================================
# Each retention brief must include the subscriber's
# segment assignment produced during Part C clustering.
# =====================================================

priority_segments = segments_df[
    segments_df["subscriber_id"]
    .isin(priority_ids)
].copy()

print(
    "\n=== PRIORITY SEGMENTS ==="
)

print(
    "Rows:",
    len(priority_segments)
)

print(
    "Unique Segments:",
    priority_segments["segment_name"]
    .nunique()
)

# =====================================================
# PRIORITY FEATURE RECORDS
# =====================================================
# Extract the complete feature rows for the
# 15 subscribers selected in Part C.
#
# These rows will be used later for:
# - model re-scoring
# - retention brief generation
# =====================================================

priority_features = model_df[
    model_df["subscriber_id"]
    .isin(priority_ids)
].copy()

print(
    "\n=== PRIORITY FEATURES ==="
)

print(
    "Rows:",
    len(priority_features)
)

print(
    "Unique Subscribers:",
    priority_features["subscriber_id"]
    .nunique()
)

# =====================================================
# MODEL RE-SCORING VALIDATION
# =====================================================
# Task 5 requires that each subscriber can be
# re-scored using the saved Part B model.
#
# This step validates that the saved pipeline can
# score the reconstructed feature data.
# =====================================================

feature_columns = [
    column
    for column in priority_features.columns
    if column not in [
        "subscriber_id",
        "churned",
    ]
]

X_priority = priority_features[
    feature_columns
].copy()

# SQLite may return None values.
# Convert None -> NaN before scoring so that the
# preprocessing pipeline handles missing values
# exactly as it did in Part B.
X_priority = X_priority.replace(
    {None: np.nan}
)

priority_probabilities = (
    churn_model.predict_proba(
        X_priority
    )[:, 1]
)

print(
    "\n=== MODEL RE-SCORING ==="
)

print(
    "Subscribers Scored:",
    len(priority_probabilities)
)

print(
    "First Probability:",
    round(
        priority_probabilities[0],
        4
    )
)

# =====================================================
# PROBABILITY VALIDATION
# Match by subscriber_id, not row order.
# =====================================================

rescored_df = pd.DataFrame(
    {
        "subscriber_id":
            priority_features["subscriber_id"],
        "rescored_probability":
            priority_probabilities,
    }
)

validation_df = priority_df.merge(
    rescored_df,
    on="subscriber_id",
    how="left",
)

validation_df["match"] = (
    validation_df["rescored_probability"]
    .round(4)
    ==
    validation_df["churn_probability"]
    .round(4)
)

print(
    "\n=== PROBABILITY VALIDATION ==="
)

print(
    "Matches:",
    validation_df["match"].sum()
)

print(
    "Total:",
    len(validation_df)
)

# =====================================================
# RISK BAND ASSIGNMENT
# =====================================================
# Assignment rules:
#
# High   : probability >= 0.40
# Medium : probability >= 0.20
# Low    : probability < 0.20
# =====================================================

def get_risk_band(probability):
    """
    Convert churn probability into a risk band.
    """

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


validation_df["risk_band"] = (
    validation_df["rescored_probability"]
    .apply(get_risk_band)
)

print(
    "\n=== RISK BANDS ==="
)

print(
    validation_df["risk_band"]
    .value_counts()
)

# =====================================================
# SEGMENT VALIDATION
# =====================================================
# Segment information already exists in the
# retention priority file produced in Part C.
# =====================================================

print(
    "\n=== SEGMENT VALIDATION ==="
)

print(
    validation_df[
        "segment_name"
    ].value_counts()
)

# =====================================================
# RETENTION BRIEF MODEL
# =====================================================
# Validates the model response before it is written
# to the final JSONL output.
# =====================================================

from typing import Literal

from pydantic import BaseModel


class RetentionBrief(BaseModel):
    """
    Validated retention brief.
    """

    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low",
    ]

    recommended_action: str

    policy_source: str

# =====================================================
# RAG RETRIEVAL
# =====================================================
# Reuse the policy retrieval function from Task 4.
# =====================================================

from services.rag_assistant import retrieve

# =====================================================
# RETENTION BRIEF PARSER
# =====================================================

brief_parser = PydanticOutputParser(
    pydantic_object=RetentionBrief
)

# =====================================================
# BUILD RETENTION BRIEF
# =====================================================
# Assignment-required workflow:
# 1. Retrieve top 3 policy chunks
# 2. Send facts + policy context to LLM
# 3. Parse JSON response
# 4. Validate consistency
# =====================================================

def build_brief(row):
    """
    Generate one validated retention brief.
    """

    subscriber_id = row["subscriber_id"]
    risk_band = row["risk_band"]

    tenure_months = int(
        row["tenure_months"]
    )

    failed_recharges = int(
        row["n_failed_6m"]
    )

    segment_name = row["segment_name"]

    retrieval_query = (
        f"retention offer for a "
        f"{risk_band} risk subscriber "
        f"with {tenure_months} months tenure "
        f"and {failed_recharges} failed recharges"
    )

    chunks = retrieve(
        retrieval_query,
        k=3,
    )

    context_parts = []

    for chunk in chunks:

        context_parts.append(
            f"[{chunk['source']}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(
        context_parts
    )

    messages = [
        {
            "role": "system",
            "content":
                "RETENTION BRIEF\n\n"
                "Reply with one JSON object only. "
                "Use only the policy context."
        },
        {
            "role": "user",
            "content":
                f"FACTS:\n"
                f"subscriber_id: {subscriber_id}\n"
                f"risk_band: {risk_band}\n"
                f"tenure_months: {tenure_months}\n"
                f"failed_recharges_6m: {failed_recharges}\n"
                f"segment: {segment_name}\n\n"
                f"POLICY CONTEXT:\n"
                f"{context}"
        }
    ]

    raw_response = call_llm(
        messages
    )

    brief = brief_parser.parse(
        raw_response
    )

    assert (
        brief.subscriber_id
        == subscriber_id
    )

    assert (
        brief.risk_band
        == risk_band
    )

    assert (
        brief.policy_source
        ==
        "retention_offers_policy.txt"
    )

    return brief

print(
    "\n=== RETENTION MODEL ==="
)

sample_brief = RetentionBrief(
    subscriber_id="TP00001",
    risk_band="High",
    recommended_action="Test action",
    policy_source="retention_offers_policy.txt",
)

print(
    sample_brief.policy_source
)

# =====================================================
# RETENTION POLICY
# =====================================================
# Task 5 requires all recommendations to come from
# retention_offers_policy.txt.
# =====================================================

retention_policy_text = Path(
    "data/policies/retention_offers_policy.txt"
).read_text()

print(
    "\n=== RETENTION POLICY ==="
)

print(
    "Characters:",
    len(retention_policy_text)
)

# =====================================================
# SUBSCRIBER FACTS
# =====================================================
# Build the factual inputs required by the retention
# brief prompt:
#
# - subscriber_id
# - risk_band
# - tenure_months
# - failed_recharges_6m
# - segment
# =====================================================

brief_facts = validation_df.merge(
    priority_features[
        [
            "subscriber_id",
            "tenure_months",
            "n_failed_6m",
        ]
    ],
    on="subscriber_id",
    how="left",
)

print(
    "\n=== BRIEF TEST ==="
)

test_brief = build_brief(
    brief_facts.iloc[0]
)

print(
    test_brief
)

print(
    "\n=== BRIEF FACTS ==="
)

print(
    "Rows:",
    len(brief_facts)
)

print(
    brief_facts[
        [
            "subscriber_id",
            "risk_band",
            "tenure_months",
            "n_failed_6m",
            "segment_name",
        ]
    ]
    .head(3)
)

# =====================================================
# BUILD RETENTION BRIEFS
# =====================================================
# Convert subscriber facts into validated retention
# brief records and write them to JSONL.
# =====================================================

brief_records = []

for _, row in brief_facts.iterrows():

    brief = build_brief(row)

    brief_records.append(brief)

# =====================================================
# WRITE OUTPUT FILE
# =====================================================

with open(
    "outputs/retention_briefs.jsonl",
    "w",
) as f:

    for brief in brief_records:

        f.write(
            brief.model_dump_json()
            + "\n"
        )

print(
    "\nSaved: outputs/retention_briefs.jsonl"
)

# =====================================================
# BRIEF VALIDATION SUMMARY
# =====================================================

summary_df = pd.DataFrame(
    [
        brief.model_dump()
        for brief in brief_records
    ]
)

print(
    "\nPolicy Sources:"
)

print(
    summary_df["policy_source"]
    .value_counts()
)

print(
    "\n=== RETENTION BRIEF SUMMARY ==="
)

print(
    "Valid Briefs:",
    len(brief_records)
)

print(
    "\nRisk Bands:"
)

print(
    summary_df["risk_band"]
    .value_counts()
)

print(
    "\nRecommended Actions:"
)

print(
    summary_df["recommended_action"]
    .value_counts()
)