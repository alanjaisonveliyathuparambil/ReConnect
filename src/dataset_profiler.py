import pandas as pd

from src.column_mapper import (
    coerce_numeric_columns,
    detect_column_roles
)


def profile_dataset(data):
    if data is None or data.empty:
        raise ValueError("The uploaded dataset is empty.")

    columns = [str(column) for column in data.columns]

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate column names were found.")

    # Initial role check to protect ID and target from numeric coercion
    initial_info = {
        "columns": columns,
        "numeric_columns": data.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": data.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    }
    initial_roles = detect_column_roles(initial_info, data=data)
    protected = [
        col for col in [initial_roles["customer_id"], initial_roles["target_column"]]
        if col is not None
    ]

    cleaned_data = coerce_numeric_columns(data, protected_columns=protected)

    numeric_columns = cleaned_data.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = cleaned_data.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    dataset_info = {
        "columns": columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns
    }

    roles = detect_column_roles(
        dataset_info,
        data=cleaned_data
    )

    target_column = roles["target_column"]

    if target_column:
        target_values = (
            cleaned_data[target_column]
            .dropna()
            .astype(str)
            .str.strip()
            .value_counts()
            .to_dict()
        )
    else:
        target_values = {}

    usable_feature_count = (
        len(roles["numeric_features"]) + len(roles["categorical_features"])
    )

    available_analyses = []

    if target_column and usable_feature_count >= 1:
        available_analyses.append("Churn Prediction")

    if usable_feature_count >= 1:
        available_analyses.append("Customer Segmentation")

    if roles["age"] or roles["gender"]:
        available_analyses.append("Demographic Analysis")

    if roles["income"]:
        available_analyses.append("Income Analysis")

    if roles["spending"] or roles["customer_value"] or roles["monthly_charges"]:
        available_analyses.append("Spending & Value Analysis")

    if roles["purchase_count"] or roles["purchase_recency"]:
        available_analyses.append("Purchase Behaviour Analysis")

    if roles["engagement"]:
        available_analyses.append("Engagement Analysis")

    missing_values = {
        str(column): int(cleaned_data[column].isna().sum())
        for column in cleaned_data.columns
    }

    missing_percentage = {
        str(column): round(
            cleaned_data[column].isna().mean() * 100,
            2
        )
        for column in cleaned_data.columns
    }

    profile = {
        "total_records": len(cleaned_data),
        "total_columns": len(cleaned_data.columns),
        "columns": columns,
        "numeric_columns": [str(column) for column in numeric_columns],
        "categorical_columns": [str(column) for column in categorical_columns],
        "customer_id_column": roles["customer_id"],
        "target_column": target_column,
        "target_values": target_values,
        "available_analyses": available_analyses,
        "usable_feature_count": usable_feature_count,
        "missing_values": missing_values,
        "missing_percentage": missing_percentage,
        "duplicate_records": int(cleaned_data.duplicated().sum()),
        "column_roles": roles
    }

    return profile