"""
Shared feature engineering utilities.

This module contains the exact feature-building logic
used in Part B. It is imported by both:

- train_churn_model.py
- copilot.py

This guarantees that subscribers are re-scored using
the same feature definitions that were used during
model training.
"""

import pandas as pd


# =====================================================
# SNAPSHOT DATE
# =====================================================
# All behavioral features are computed relative to the
# assignment snapshot date.
#
# Feature:
# recency_days
#
# = days since most recent successful recharge
# =====================================================

SNAP_DATE = pd.Timestamp("2026-03-31")


# =====================================================
# FEATURE ENGINEERING
# =====================================================
# Creates the recharge-derived features required by
# the churn model:
#
# n_success_6m
#   Number of successful recharges
#
# n_failed_6m
#   Number of failed recharges
#
# recency_days
#   Days since most recent successful recharge
#
# Missing count values are treated as zero in the
# same way that Part B handled subscribers who have
# never recharged.
# =====================================================

def build_features(
    subscribers,
    recharges,
):
    """
    Build the Part B model feature set.

    Parameters
    ----------
    subscribers : pandas.DataFrame
        Subscriber master table.

    recharges : pandas.DataFrame
        Recharge transaction history.

    Returns
    -------
    pandas.DataFrame
        Subscriber table enriched with:
        - n_success_6m
        - n_failed_6m
        - recency_days
    """

    # -----------------------------------------------
    # Work on a copy to avoid mutating caller data
    # -----------------------------------------------

    recharges = recharges.copy()

    # -----------------------------------------------
    # Ensure recharge_date is datetime
    # -----------------------------------------------

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # -----------------------------------------------
    # Successful recharge count per subscriber
    # -----------------------------------------------

    success_counts = (
        recharges[
            recharges["status"] == "success"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    # -----------------------------------------------
    # Failed recharge count per subscriber
    # -----------------------------------------------

    failed_counts = (
        recharges[
            recharges["status"] == "failed"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # -----------------------------------------------
    # Most recent successful recharge
    # -----------------------------------------------

    last_success = (
        recharges[
            recharges["status"] == "success"
        ]
        .groupby("subscriber_id")[
            "recharge_date"
        ]
        .max()
    )

    # -----------------------------------------------
    # Recency = snapshot date - latest success
    # -----------------------------------------------

    recency_days = (
        SNAP_DATE - last_success
    ).dt.days.rename(
        "recency_days"
    )

    # -----------------------------------------------
    # Join engineered features to subscriber table
    # -----------------------------------------------

    model_df = subscribers.merge(
        success_counts,
        on="subscriber_id",
        how="left",
    )

    model_df = model_df.merge(
        failed_counts,
        on="subscriber_id",
        how="left",
    )

    model_df = model_df.merge(
        recency_days,
        on="subscriber_id",
        how="left",
    )

    # -----------------------------------------------
    # Subscribers without recharge history receive
    # zero counts for success/failure features.
    # This matches the Part B implementation.
    # -----------------------------------------------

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

    return model_df