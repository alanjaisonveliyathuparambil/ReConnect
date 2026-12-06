import pandas as pd


def _numeric_list(df: pd.DataFrame, col: str):
    if not col or col not in df.columns:
        return None
    return pd.to_numeric(df[col], errors="coerce").tolist()


def _string_list(df: pd.DataFrame, col: str):
    if not col or col not in df.columns:
        return None
    return df[col].fillna("").astype(str).str.strip().str.lower().tolist()


def generate_recommendations(data: pd.DataFrame, roles: dict = None) -> pd.DataFrame:
    result = data.copy()
    roles = roles or {}
    n_rows = len(result)

    income_col = roles.get("income")
    spending_col = roles.get("spending")
    value_col = roles.get("customer_value")
    monthly_col = roles.get("monthly_charges")
    tenure_col = roles.get("tenure")
    contract_col = roles.get("contract")
    recency_col = roles.get("purchase_recency") or (
        "Days_Since_Last_Purchase" if "Days_Since_Last_Purchase" in result.columns else None
    )
    age_col = roles.get("age")

    def get_quantiles(col):
        if col and col in result.columns:
            s = pd.to_numeric(result[col], errors="coerce").dropna()
            if len(s) > 0:
                return float(s.quantile(0.25)), float(s.median()), float(s.quantile(0.75))
        return None, None, None

    inc_q25, _, inc_q75 = get_quantiles(income_col)
    spd_q25, _, spd_q75 = get_quantiles(spending_col)
    _, _, val_q75 = get_quantiles(value_col)
    _, mon_med, _ = get_quantiles(monthly_col)

    recency_vals = _numeric_list(result, recency_col)
    login_vals = _numeric_list(result, "Login_Frequency")
    cart_vals = _numeric_list(result, "Cart_Abandonment_Rate")
    returns_vals = _numeric_list(result, "Returns_Rate")
    contract_vals = _string_list(result, contract_col)
    tenure_vals = _numeric_list(result, tenure_col)
    tech_vals = _string_list(result, "TechSupport")
    sec_vals = _string_list(result, "OnlineSecurity")
    monthly_vals = _numeric_list(result, monthly_col)
    income_vals = _numeric_list(result, income_col)
    spending_vals = _numeric_list(result, spending_col)
    value_vals = _numeric_list(result, value_col)
    age_vals = _numeric_list(result, age_col)

    recommendations = []

    for i in range(n_rows):
        actions = []

        if recency_vals is not None:
            days = recency_vals[i]
            if pd.notna(days):
                if days >= 90:
                    actions.append("Send personalized win-back incentive (90+ days inactive)")
                elif days >= 30:
                    actions.append("Send timely purchase reminder")

        if login_vals is not None:
            logins = login_vals[i]
            if pd.notna(logins) and logins < 3:
                actions.append("Trigger re-engagement email campaign")

        if cart_vals is not None:
            cart = cart_vals[i]
            if pd.notna(cart):
                cart = cart / 100.0 if cart > 1 else cart
                if cart >= 0.70:
                    actions.append("Offer checkout cart-recovery discount")

        if returns_vals is not None:
            ret = returns_vals[i]
            if pd.notna(ret):
                ret = ret / 100.0 if ret > 1 else ret
                if ret >= 0.30:
                    actions.append("Schedule product-fit & support follow-up")

        if contract_vals is not None and "month" in contract_vals[i]:
            actions.append("Pitch annual/long-term contract upgrade with loyalty discount")

        if tenure_vals is not None:
            ten = tenure_vals[i]
            if pd.notna(ten) and ten < 12:
                actions.append("Enroll in early-tenure onboarding & milestone rewards")

        if tech_vals is not None and tech_vals[i] == "no":
            actions.append("Offer bundled technical support package")

        if sec_vals is not None and sec_vals[i] == "no":
            actions.append("Introduce online security add-on")

        if monthly_vals is not None and mon_med is not None:
            chg = monthly_vals[i]
            if pd.notna(chg) and chg > mon_med * 1.35:
                actions.append("Review high monthly plan and offer tailored value tier")

        inc_v = income_vals[i] if income_vals is not None else None
        spd_v = spending_vals[i] if spending_vals is not None else None

        if (
            inc_v is not None and spd_v is not None
            and pd.notna(inc_v) and pd.notna(spd_v)
            and inc_q75 is not None and spd_q75 is not None
        ):
            if inc_v >= inc_q75 and spd_v >= spd_q75:
                actions.append("Invite to VIP loyalty tier with exclusive early-access perks")
            elif inc_v >= inc_q75 and spd_v <= spd_q25:
                actions.append("High purchasing power / low spend: send curated premium catalog")
            elif inc_v <= inc_q25 and spd_v >= spd_q75:
                actions.append("High engagement on modest income: offer bundle deals & reward points")
            elif inc_v <= inc_q25 and spd_v <= spd_q25:
                actions.append("Promote entry-level value packs and seasonal discounts")
        else:
            if spd_v is not None and pd.notna(spd_v):
                if spd_q75 is not None and spd_v >= spd_q75:
                    actions.append("Recognize top spender with VIP loyalty rewards")
                elif spd_q25 is not None and spd_v <= spd_q25:
                    actions.append("Stimulate repeat spending with targeted promotional voucher")

            if inc_v is not None and pd.notna(inc_v) and inc_q75 is not None and inc_v >= inc_q75:
                actions.append("Target with premium product recommendations")

        if spending_vals is None and value_vals is not None and val_q75 is not None:
            c_val = value_vals[i]
            if pd.notna(c_val) and c_val >= val_q75:
                actions.append("Prioritize account retention as top-quartile revenue contributor")

        if age_vals is not None and not actions:
            age_v = age_vals[i]
            if pd.notna(age_v):
                if age_v < 30:
                    actions.append("Engage via mobile-first campaigns and social referral rewards")
                elif age_v >= 55:
                    actions.append("Provide simplified concierge support and loyalty perks")

        if not actions:
            actions.append("Maintain regular customer engagement and periodic check-ins")

        recommendations.append(actions[:4])

    result["Retention_Recommendations"] = recommendations
    return result