
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


# ============================================================
# CONFIGURATION
# ============================================================

PSI_LOW_THRESHOLD = 0.10
PSI_HIGH_THRESHOLD = 0.25

KS_P_VALUE_THRESHOLD = 0.05


# ============================================================
# POPULATION STABILITY INDEX
# ============================================================

def calculate_psi(
    expected,
    actual,
    bins=10
):

    """
    Calculate Population Stability Index.

    expected: Training/reference feature values
    actual: New/production feature values

    Interpretation:
        PSI < 0.10       Low drift
        PSI 0.10 - 0.25  Moderate drift
        PSI > 0.25       High drift
    """

    expected = pd.Series(
        expected
    ).dropna().astype(float)

    actual = pd.Series(
        actual
    ).dropna().astype(float)

    if len(expected) == 0 or len(actual) == 0:
        return np.nan

    if not np.isfinite(expected).all():
        expected = expected[
            np.isfinite(expected)
        ]

    if not np.isfinite(actual).all():
        actual = actual[
            np.isfinite(actual)
        ]

    if len(expected) == 0 or len(actual) == 0:
        return np.nan

    if expected.nunique() <= 1:
        if actual.nunique() <= 1:
            return 0.0 if expected.iloc[0] == actual.iloc[0] else np.inf

        return np.inf

    # Create bins using the reference distribution.
    quantiles = np.linspace(
        0,
        1,
        bins + 1
    )

    breakpoints = np.unique(
        expected.quantile(quantiles).to_numpy()
    )

    # A constant reference distribution is not suitable
    # for quantile-based binning.
    if len(breakpoints) < 2:
        return np.nan

    # Expand edge bins to include incoming values.
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_counts = np.histogram(
        expected,
        bins=breakpoints
    )[0]

    actual_counts = np.histogram(
        actual,
        bins=breakpoints
    )[0]

    # Smooth zero-frequency bins.
    epsilon = 0.0001

    expected_pct = (
        expected_counts + epsilon
    ) / (
        expected_counts.sum()
        + epsilon * len(expected_counts)
    )

    actual_pct = (
        actual_counts + epsilon
    ) / (
        actual_counts.sum()
        + epsilon * len(actual_counts)
    )

    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(
            actual_pct / expected_pct
        )
    )

    return float(psi)


# ============================================================
# PSI STATUS
# ============================================================

def drift_status(psi):

    """
    Convert PSI into a readable drift status.
    """

    if pd.isna(psi):
        return "Not Available"

    if psi < PSI_LOW_THRESHOLD:
        return "Low Drift"

    elif psi <= PSI_HIGH_THRESHOLD:
        return "Moderate Drift"

    else:
        return "High Drift"


# ============================================================
# KOLMOGOROV-SMIRNOV TEST
# ============================================================

def calculate_ks(
    expected,
    actual
):

    """
    Perform two-sample KS test.

    Returns:
        KS statistic
        p-value
    """

    expected = pd.Series(
        expected
    ).dropna().astype(float)

    actual = pd.Series(
        actual
    ).dropna().astype(float)

    expected = expected[
        np.isfinite(expected)
    ]

    actual = actual[
        np.isfinite(actual)
    ]

    if len(expected) == 0 or len(actual) == 0:
        return np.nan, np.nan

    result = ks_2samp(
        expected,
        actual,
        alternative="two-sided",
        method="auto"
    )

    return (
        float(result.statistic),
        float(result.pvalue)
    )


# ============================================================
# KS STATUS
# ============================================================

def ks_status(p_value):

    """
    Interpret KS test p-value.

    A small p-value indicates evidence that
    the two distributions differ.
    """

    if pd.isna(p_value):
        return "Not Available"

    if p_value < KS_P_VALUE_THRESHOLD:
        return "Distribution Changed"

    return "No Significant Change"


# ============================================================
# FEATURE DRIFT REPORT
# ============================================================

def calculate_feature_drift(
    reference_df,
    current_df,
    features=None,
    bins=10
):

    """
    Compare reference and current datasets.

    Example:
        report = calculate_feature_drift(
            training_data,
            production_data,
            features=[
                "academic_score",
                "entrance_score",
                "attendance"
            ]
        )
    """

    if features is None:

        features = [
            col for col in reference_df.columns
            if col in current_df.columns
        ]

    results = []

    for feature in features:

        if (
            feature not in reference_df.columns
            or feature not in current_df.columns
        ):
            continue

        reference_values = pd.to_numeric(
            reference_df[feature],
            errors="coerce"
        )

        current_values = pd.to_numeric(
            current_df[feature],
            errors="coerce"
        )

        psi = calculate_psi(
            reference_values,
            current_values,
            bins=bins
        )

        ks_statistic, p_value = calculate_ks(
            reference_values,
            current_values
        )

        results.append({

            "Feature": feature,

            "Reference Mean": reference_values.mean(),

            "Current Mean": current_values.mean(),

            "Reference Count": reference_values.count(),

            "Current Count": current_values.count(),

            "PSI": psi,

            "PSI Status": drift_status(psi),

            "KS Statistic": ks_statistic,

            "KS P-Value": p_value,

            "KS Status": ks_status(p_value)

        })

    return pd.DataFrame(results)


# ============================================================
# OVERALL DRIFT SUMMARY
# ============================================================

def get_overall_drift_status(
    drift_report
):

    """
    Summarize overall feature drift.

    The status is based on PSI results.
    """

    if drift_report.empty:
        return "Not Available"

    high_count = (
        drift_report["PSI Status"]
        == "High Drift"
    ).sum()

    moderate_count = (
        drift_report["PSI Status"]
        == "Moderate Drift"
    ).sum()

    if high_count > 0:
        return "High Drift"

    elif moderate_count > 0:
        return "Moderate Drift"

    return "Low Drift"


# ============================================================
# MODEL INPUT VALIDATION
# ============================================================

def validate_input_data(
    df,
    required_features
):

    """
    Validate incoming prediction data.
    """

    missing_columns = [
        col for col in required_features
        if col not in df.columns
    ]

    if missing_columns:

        return {
            "valid": False,
            "message": (
                f"Missing features: {missing_columns}"
            )
        }

    numeric_df = df[
        required_features
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if numeric_df.isnull().any().any():

        return {
            "valid": False,
            "message": "Missing or non-numeric feature values found"
        }

    if not np.isfinite(
        numeric_df.to_numpy(dtype=float)
    ).all():

        return {
            "valid": False,
            "message": "Infinite values found in input data"
        }

    return {
        "valid": True,
        "message": "Input data validation successful"
    }


# ============================================================
# MONITORING SUMMARY
# ============================================================

def generate_monitoring_summary(
    drift_report
):

    """
    Generate monitoring summary for Streamlit dashboard.
    """

    if drift_report.empty:

        return {
            "overall_status": "Not Available",
            "total_features": 0,
            "high_drift_features": 0,
            "moderate_drift_features": 0,
            "low_drift_features": 0
        }

    return {

        "overall_status": get_overall_drift_status(
            drift_report
        ),

        "total_features": len(drift_report),

        "high_drift_features": int(
            (
                drift_report["PSI Status"]
                == "High Drift"
            ).sum()
        ),

        "moderate_drift_features": int(
            (
                drift_report["PSI Status"]
                == "Moderate Drift"
            ).sum()
        ),

        "low_drift_features": int(
            (
                drift_report["PSI Status"]
                == "Low Drift"
            ).sum()
        )

    }
