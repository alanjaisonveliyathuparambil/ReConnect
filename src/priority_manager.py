import pandas as pd


def _normalize_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0).clip(lower=0)
    max_val = numeric.max()
    if max_val > 0:
        return (numeric / max_val) * 100
    return pd.Series(0.0, index=series.index)


def prioritize_customers(data: pd.DataFrame, roles: dict = None) -> pd.DataFrame:
    result = data.copy()
    roles = roles or {}

    has_churn_prob = "Churn_Probability" in result.columns

    # Find best available monetary / value column
    value_col = (
        roles.get("customer_value")
        or roles.get("monthly_charges")
        or next(
            (c for c in ["Lifetime_Value", "TotalCharges", "MonthlyCharges"] if c in result.columns),
            None
        )
    )
    spending_col = roles.get("spending")
    income_col = roles.get("income")

    value_score = (
        _normalize_series(result[value_col])
        if value_col and value_col in result.columns
        else None
    )
    spending_score = (
        _normalize_series(result[spending_col])
        if spending_col and spending_col in result.columns
        else None
    )
    income_score = (
        _normalize_series(result[income_col])
        if income_col and income_col in result.columns
        else None
    )

    indicators = pd.to_numeric(
        result.get("Indicator_Count", pd.Series(0, index=result.index)),
        errors="coerce"
    ).fillna(0)
    indicator_score = (indicators / 5 * 100).clip(0, 100)

    if has_churn_prob:
        # Path A: Churn dataset prioritisation (Risk + Indicators + Customer Value)
        probability = pd.to_numeric(result["Churn_Probability"], errors="coerce").fillna(0)
        if probability.max() <= 1:
            probability = probability * 100
        probability = probability.clip(0, 100)

        result["Risk_Level"] = probability.map(
            lambda score: "High" if score >= 70
            else "Medium" if score >= 40
            else "Low"
        )

        v_component = value_score if value_score is not None else pd.Series(0.0, index=result.index)
        result["Priority_Score"] = (
            probability * 0.70
            + indicator_score * 0.20
            + v_component * 0.10
        ).clip(0, 100).round(2)

    else:
        # Path B: Non-churn dataset prioritisation (Spending + Value + Income)
        weighted_parts = []
        if spending_score is not None:
            weighted_parts.append((spending_score, 0.50))
        if value_score is not None:
            weighted_parts.append((value_score, 0.35))
        if income_score is not None:
            weighted_parts.append((income_score, 0.15))

        if not weighted_parts:
            result["Priority_Score"] = 0.0
            result["Priority_Level"] = "Not Available"
            return result

        total_weight = sum(w for _, w in weighted_parts)
        combined = sum(series * (w / total_weight) for series, w in weighted_parts)
        result["Priority_Score"] = combined.clip(0, 100).round(2)

    result["Priority_Level"] = result["Priority_Score"].map(
        lambda score: "High" if score >= 70
        else "Medium" if score >= 40
        else "Low"
    )

    return result.sort_values(
        "Priority_Score",
        ascending=False
    )