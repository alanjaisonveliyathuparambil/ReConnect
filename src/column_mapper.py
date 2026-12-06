import re
import pandas as pd


def normalize_column_name(column_name):
    """Convert column names into a consistent lowercase alphanumeric string."""
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(column_name).strip().lower()
    )


COLUMN_ALIASES = {
    "customer_id": {
        "customerid", "clientid", "userid", "user_id",
        "accountid", "subscriberid", "memberid",
        "customerreference", "customerkey", "id"
    },
    "target": {
        "churn", "churned", "ischurned", "churnstatus",
        "cancellationstatus", "cancelled", "canceled",
        "iscancelled", "iscanceled", "exited", "attrition",
        "leftcompany", "customerlost"
    },
    "age": {
        "age", "customerage", "clientage"
    },
    "gender": {
        "gender", "genre", "sex"
    },
    "income": {
        "annualincome", "annualincomek", "monthlyincome",
        "yearlyincome", "income", "salary", "salaryrange"
    },
    "spending": {
        "spendingscore", "spendingscore1100", "spending",
        "totalspending", "totalspent", "purchaseamount",
        "amountspent", "totalpurchaseamount"
    },
    "customer_value": {
        "lifetimevalue", "customervalue", "totalcharges",
        "totalrevenue", "revenue", "totalamount",
        "totalpurchasesvalue", "clv", "ltv"
    },
    "monthly_charges": {
        "monthlycharges", "monthlyspend", "monthlyfee",
        "monthlybill", "recurringcharges"
    },
    "purchase_count": {
        "totalpurchases", "purchasecount", "numberofpurchases",
        "orders", "totalorders", "ordercount", "frequency"
    },
    "purchase_recency": {
        "dayssincelastpurchase", "dayssincelastorder",
        "recency", "lastpurchasedays"
    },
    "tenure": {
        "tenure", "tenuremonths", "membershipyears",
        "membershipduration", "customerlifetime"
    },
    "contract": {
        "contract", "contracttype", "subscriptiontype",
        "plan", "plantype"
    },
    "engagement": {
        "loginfrequency", "logins", "sessionduration",
        "sessiondurationavg", "emailopenrate",
        "websitevisits", "visits", "engagementscore"
    },
    "location": {
        "country", "city", "state", "region",
        "location", "address"
    },
    "date": {
        "date", "signupdate", "registrationdate",
        "createddate", "lastpurchasedate",
        "lastactivitydate", "transactiondate"
    }
}


POSITIVE_TARGET_VALUES = {
    "yes", "true", "1", "1.0", "churned", "cancelled",
    "canceled", "exited", "left", "lost"
}

NEGATIVE_TARGET_VALUES = {
    "no", "false", "0", "0.0", "active", "retained",
    "notchurned", "not churned", "stayed", "existing"
}


def coerce_numeric_columns(data, protected_columns=None):
    """
    Convert object/string columns that contain >= 85% numeric values
    (such as IBM Telco's 'TotalCharges' with blank spaces) into numeric dtype.
    """
    result = data.copy()
    protected = set(protected_columns or [])

    for column in result.columns:
        if column in protected:
            continue
        if pd.api.types.is_numeric_dtype(result[column]):
            continue

        non_null = result[column].dropna().astype(str).str.strip()
        non_null = non_null[non_null != ""]
        if len(non_null) == 0:
            continue

        cleaned = non_null.str.replace(r"[$,]", "", regex=True)
        converted = pd.to_numeric(cleaned, errors="coerce")

        if converted.notna().mean() >= 0.85:
            full_cleaned = (
                result[column]
                .astype(str)
                .str.strip()
                .str.replace(r"[$,]", "", regex=True)
            )
            result[column] = pd.to_numeric(full_cleaned, errors="coerce")

    return result


def detect_target_column(columns, data=None):
    """
    Find a likely churn target using its column name.
    When data is provided, validate that it has 2 distinct valid classes.
    """
    normalized_columns = {
        normalize_column_name(column): column
        for column in columns
    }

    target_column = None
    for alias in COLUMN_ALIASES["target"]:
        normalized_alias = normalize_column_name(alias)
        if normalized_alias in normalized_columns:
            target_column = normalized_columns[normalized_alias]
            break

    if target_column is None:
        return None

    if data is None:
        return target_column

    values = data[target_column].dropna()
    if values.nunique() != 2:
        return None

    normalized_vals = {
        str(v).strip().lower() for v in values.unique()
    }
    valid_vocab = POSITIVE_TARGET_VALUES | NEGATIVE_TARGET_VALUES
    if not normalized_vals.issubset(valid_vocab):
        return None

    return target_column


def detect_column_roles(dataset_info, data=None):
    """
    Identify customer IDs, targets, semantic business roles, and ML features.
    """
    columns = dataset_info.get("columns", [])
    numeric_columns = dataset_info.get("numeric_columns", [])
    categorical_columns = dataset_info.get("categorical_columns", [])

    normalized_columns = {
        normalize_column_name(column): column
        for column in columns
    }

    detected = {}
    for role, aliases in COLUMN_ALIASES.items():
        detected[role] = None
        for alias in aliases:
            normalized_alias = normalize_column_name(alias)
            if normalized_alias in normalized_columns:
                detected[role] = normalized_columns[normalized_alias]
                break

    customer_id = detected["customer_id"]
    target_column = detect_target_column(columns, data)
    detected["target"] = target_column

    # Collect all location columns (e.g. both Country and City if present)
    location_aliases = {normalize_column_name(a) for a in COLUMN_ALIASES["location"]}
    location_columns = [
        col for col in columns
        if normalize_column_name(col) in location_aliases
    ]

    excluded = {customer_id, target_column, "Customer_Reference", "Churned"}

    numeric_features = [
        column for column in numeric_columns
        if column not in excluded
    ]

    categorical_features = [
        column for column in categorical_columns
        if column not in excluded
    ]

    classified_columns = set(numeric_features + categorical_features)
    if customer_id:
        classified_columns.add(customer_id)
    if target_column:
        classified_columns.add(target_column)

    unclassified_columns = [
        column for column in columns
        if column not in classified_columns
    ]

    return {
        "customer_id": customer_id,
        "target_column": target_column,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "unclassified_columns": unclassified_columns,
        "all_columns": columns,
        "age": detected["age"],
        "gender": detected["gender"],
        "income": detected["income"],
        "spending": detected["spending"],
        "customer_value": detected["customer_value"],
        "monthly_charges": detected["monthly_charges"],
        "purchase_count": detected["purchase_count"],
        "purchase_recency": detected["purchase_recency"],
        "tenure": detected["tenure"],
        "contract": detected["contract"],
        "engagement": detected["engagement"],
        "location": detected["location"],
        "location_columns": location_columns,
        "date": detected["date"]
    }