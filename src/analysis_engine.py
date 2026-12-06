import pandas as pd

from src.column_mapper import coerce_numeric_columns
from src.customer_analysis import classify_customers
from src.customer_segmentation import segment_customers
from src.dataset_profiler import profile_dataset
from src.priority_manager import prioritize_customers
from src.recommendation_engine import generate_recommendations
from src.retention_analysis import analyze_engagement, predict_churn


def prepare_dataset_analysis(data: pd.DataFrame):
    """
    Universal analysis pipeline for ReConnect.
    Automatically detects dataset schema and runs either:
      Path A: Supervised Churn Prediction & Retention Intelligence
      Path B: Unsupervised Customer Segmentation & Descriptive Intelligence
    """
    if data is None or data.empty:
        raise ValueError("Dataset is empty.")

    profile = profile_dataset(data)
    roles = profile["column_roles"]

    protected = [
        col for col in [roles.get("customer_id"), roles.get("target_column")]
        if col is not None
    ]
    result = coerce_numeric_columns(data, protected_columns=protected)

    if "Customer_Reference" not in result.columns:
        result.insert(
            0,
            "Customer_Reference",
            [f"REC-{i:05d}" for i in range(1, len(result) + 1)]
        )

    # Activity status works on any dataset that has a purchase recency column
    result = classify_customers(result, roles=roles)

    if profile["target_column"] and profile["usable_feature_count"] >= 1:
        result = predict_churn(result)
        result = analyze_engagement(result, roles=roles)
        result = generate_recommendations(result, roles=roles)
        result = prioritize_customers(result, roles=roles)
        analysis_type = "Churn Prediction & Retention"
        has_churn = True
    else:
        result = segment_customers(result, roles=roles)
        result = analyze_engagement(result, roles=roles)
        result = generate_recommendations(result, roles=roles)
        result = prioritize_customers(result, roles=roles)
        analysis_type = "Customer Segmentation & Analytics"
        has_churn = False

    result["Analysis_Type"] = analysis_type
    profile["analysis_type"] = analysis_type
    profile["has_churn"] = has_churn

    return result, profile