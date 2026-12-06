from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.column_mapper import (
    NEGATIVE_TARGET_VALUES,
    POSITIVE_TARGET_VALUES,
    coerce_numeric_columns,
    detect_column_roles,
    normalize_column_name
)
from src.data_loader import get_active_dataset_path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
ACTIVE_MODEL_PATH = BASE_DIR / "models" / "active_churn_model.pkl"


def _normalize_target(data: pd.DataFrame):
    result = data.copy()

    dataset_info = {
        "columns": list(result.columns),
        "numeric_columns": result.select_dtypes(
            include="number"
        ).columns.tolist(),
        "categorical_columns": result.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()
    }

    roles = detect_column_roles(dataset_info, data=result)
    target_column = roles["target_column"]

    if target_column is None:
        raise ValueError(
            "No valid binary churn target column was found."
        )

    values = result[target_column]

    if pd.api.types.is_numeric_dtype(values):
        converted = pd.to_numeric(values, errors="coerce")
        if not set(converted.dropna().unique()).issubset({0, 1}):
            raise ValueError(
                "The numeric churn target must contain only 0 and 1."
            )
        result["Churned"] = converted
    else:
        normalized = values.astype("string").str.strip().str.lower()
        converted = normalized.map(
            lambda value: (
                1 if value in POSITIVE_TARGET_VALUES
                else 0 if value in NEGATIVE_TARGET_VALUES
                else None
            )
        )
        if converted.notna().sum() == 0:
            raise ValueError(
                "The churn target values could not be interpreted."
            )
        result["Churned"] = converted

    return result, target_column, roles


def _build_rf_pipeline(numeric_columns, categorical_columns):
    transformers = []
    if numeric_columns:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_columns
        ))
    if categorical_columns:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_columns
        ))

    preprocessor = ColumnTransformer(transformers=transformers)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=60,
            random_state=42,
            class_weight="balanced",
            n_jobs=1
        ))
    ])


def predict_churn(data: pd.DataFrame) -> pd.DataFrame:
    result, target_column, roles = _normalize_target(data)

    protected = [
        col for col in [roles.get("customer_id"), target_column, "Churned", "Customer_Reference"]
        if col is not None
    ]
    result = coerce_numeric_columns(result, protected_columns=protected)

    active_path = get_active_dataset_path()

    if active_path is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Original churn model not found. Train the original model first."
            )

        bundle = joblib.load(MODEL_PATH)
        model = bundle["model"]
        preprocessor = bundle["preprocessor"]
        feature_columns = bundle["feature_columns"]

        X = result.drop(
            columns=["Churned", target_column],
            errors="ignore"
        )

        missing_columns = set(feature_columns) - set(X.columns)
        if missing_columns:
            raise ValueError(
                f"Missing customer features: {sorted(missing_columns)}"
            )

        X = X[feature_columns]
        probabilities = model.predict_proba(
            preprocessor.transform(X)
        )[:, 1]
        val_auc = None
    else:
        active_path = Path(active_path)
        cache_key = (
            active_path.name,
            active_path.stat().st_mtime_ns,
            active_path.stat().st_size
        )

        cached = None
        if ACTIVE_MODEL_PATH.exists():
            try:
                saved = joblib.load(ACTIVE_MODEL_PATH)
                if saved.get("cache_key") == cache_key:
                    cached = saved
            except Exception:
                cached = None

        if cached is None:
            excluded_columns = {
                target_column,
                "Churned",
                "Customer_Reference",
                "Customer_Status",
                "Analysis_Type"
            }

            if roles["customer_id"]:
                excluded_columns.add(roles["customer_id"])

            excluded_columns.update(
                column for column in result.columns
                if normalize_column_name(column) in {
                    "customerreference",
                    "customerid"
                }
            )

            feature_columns = [
                column for column in result.columns
                if column not in excluded_columns
                and result[column].nunique(dropna=True) > 1
            ]

            if not feature_columns:
                raise ValueError(
                    "No usable customer features were found."
                )

            X = result[feature_columns]
            y = result["Churned"]

            valid_rows = y.notna()
            X = X.loc[valid_rows]
            y = y.loc[valid_rows].astype(int)

            if y.nunique() != 2 or len(y) < 10:
                raise ValueError(
                    "The churn target must contain at least 10 valid rows across both classes."
                )

            numeric_columns = X.select_dtypes(
                include="number"
            ).columns.tolist()

            categorical_columns = [
                column for column in feature_columns
                if column not in numeric_columns
            ]

            # Out-of-sample holdout validation before fitting full deployment model
            val_auc = None
            val_acc = None
            min_class_count = int(y.value_counts().min())
            if len(y) >= 30 and min_class_count >= 5:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=0.20, random_state=42, stratify=y
                )
                eval_model = _build_rf_pipeline(numeric_columns, categorical_columns)
                eval_model.fit(X_tr, y_tr)
                te_probs = eval_model.predict_proba(X_te)[:, 1]
                te_preds = (te_probs >= 0.5).astype(int)
                val_auc = round(float(roc_auc_score(y_te, te_probs)), 4)
                val_acc = round(float(accuracy_score(y_te, te_preds)) * 100, 2)

            model = _build_rf_pipeline(numeric_columns, categorical_columns)
            model.fit(X, y)

            cached = {
                "cache_key": cache_key,
                "model": model,
                "feature_columns": feature_columns,
                "validation_auc": val_auc,
                "validation_accuracy": val_acc
            }

            ACTIVE_MODEL_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )
            joblib.dump(cached, ACTIVE_MODEL_PATH)

        model = cached["model"]
        feature_columns = cached["feature_columns"]
        val_auc = cached.get("validation_auc")
        X = result[feature_columns]
        probabilities = model.predict_proba(X)[:, 1]

    result["Churn_Probability"] = (probabilities * 100).round(2)
    result["Churn_Probability_Percentage"] = result["Churn_Probability"]
    result["Predicted_Churn"] = (probabilities >= 0.5).astype(int)
    result["Risk_Level"] = result["Churn_Probability"].map(
        lambda score: "High" if score >= 70
        else "Medium" if score >= 40
        else "Low"
    )
    if val_auc is not None:
        result.attrs["model_validation_auc"] = val_auc

    return result


def analyze_engagement(data: pd.DataFrame, roles: dict = None) -> pd.DataFrame:
    result = data.copy()

    indicators = [[] for _ in range(len(result))]
    analyzed_count = 0

    def apply_rule(col_name, label, condition_fn, is_rate=False):
        nonlocal analyzed_count
        if not col_name or col_name not in result.columns:
            return
        values = pd.to_numeric(result[col_name], errors="coerce")
        if is_rate:
            values = values.where(values <= 1, values / 100)
        matches = condition_fn(values)
        for idx, matched in enumerate(matches.fillna(False)):
            if matched:
                indicators[idx].append(label)
        analyzed_count += 1

    recency_col = (roles or {}).get("purchase_recency") or (
        "Days_Since_Last_Purchase" if "Days_Since_Last_Purchase" in result.columns else None
    )
    apply_rule(recency_col, "Long purchase inactivity (90+ days)", lambda v: v >= 90)

    engagement_col = (roles or {}).get("engagement") or (
        "Login_Frequency" if "Login_Frequency" in result.columns else None
    )
    if engagement_col and engagement_col in result.columns:
        med = pd.to_numeric(result[engagement_col], errors="coerce").median()
        threshold = 3 if engagement_col == "Login_Frequency" else (med * 0.5 if pd.notna(med) else 0)
        apply_rule(engagement_col, f"Low {engagement_col}", lambda v: v < threshold)

    if "Session_Duration_Avg" in result.columns:
        apply_rule("Session_Duration_Avg", "Short session duration", lambda v: v < 2)

    if "Cart_Abandonment_Rate" in result.columns:
        apply_rule("Cart_Abandonment_Rate", "High cart abandonment", lambda v: v >= 0.70, is_rate=True)

    if "Email_Open_Rate" in result.columns:
        apply_rule("Email_Open_Rate", "Low email engagement", lambda v: v < 0.20, is_rate=True)

    spending_col = (roles or {}).get("spending")
    if spending_col and spending_col in result.columns:
        s_vals = pd.to_numeric(result[spending_col], errors="coerce")
        q25 = s_vals.quantile(0.25)
        if pd.notna(q25):
            apply_rule(spending_col, f"Low {spending_col}", lambda v: v <= q25)

    tenure_col = (roles or {}).get("tenure")
    if tenure_col and tenure_col in result.columns:
        apply_rule(tenure_col, "Early-stage tenure", lambda v: v < 6)

    result["Engagement_Indicators"] = indicators
    result["Indicator_Count"] = [len(items) for items in indicators]

    if analyzed_count == 0:
        result["Engagement_Level"] = "Not Available"
    else:
        result["Engagement_Level"] = result["Indicator_Count"].map(
            lambda count: "Poor" if count >= 3
            else "Moderate" if count >= 1
            else "Good"
        )

    return result
