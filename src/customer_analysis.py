import pandas as pd


def classify_customers(data: pd.DataFrame, roles: dict = None) -> pd.DataFrame:
    result = data.copy()

    recency_col = None
    if roles and roles.get("purchase_recency"):
        recency_col = roles["purchase_recency"]
    elif "Days_Since_Last_Purchase" in result.columns:
        recency_col = "Days_Since_Last_Purchase"

    if not recency_col or recency_col not in result.columns:
        result["Customer_Status"] = "Not Available"
        return result

    days = pd.to_numeric(
        result[recency_col],
        errors="coerce"
    )

    result["Customer_Status"] = "Unknown"
    result.loc[days.between(0, 30), "Customer_Status"] = "Active"
    result.loc[days.between(31, 60), "Customer_Status"] = "Cooling Down"
    result.loc[days.between(61, 90), "Customer_Status"] = "Inactive"
    result.loc[days > 90, "Customer_Status"] = "Dormant"

    return result


def get_activity_summary(data: pd.DataFrame) -> dict:
    if "Customer_Status" not in data.columns:
        return {
            "available": False,
            "active": 0,
            "cooling_down": 0,
            "inactive": 0,
            "dormant": 0,
            "unknown": len(data)
        }

    counts = data["Customer_Status"].value_counts()
    not_available_only = (
        counts.get("Not Available", 0) == len(data)
    )

    return {
        "available": not not_available_only,
        "active": int(counts.get("Active", 0)),
        "cooling_down": int(counts.get("Cooling Down", 0)),
        "inactive": int(counts.get("Inactive", 0)),
        "dormant": int(counts.get("Dormant", 0)),
        "unknown": int(
            counts.get("Unknown", 0)
            + counts.get("Not Available", 0)
        )
    }