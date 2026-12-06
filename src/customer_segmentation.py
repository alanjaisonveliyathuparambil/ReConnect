import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _choose_optimal_k(X_transformed, max_k=5):
    """Select cluster count k (2..max_k) using Silhouette Score (subsampled for speed)."""
    n_samples = X_transformed.shape[0]
    upper_k = min(max_k, n_samples - 1)
    if upper_k < 2:
        return 1

    best_k = min(4, upper_k) if upper_k >= 4 else 2
    best_score = -1.0
    sample_cap = min(2000, n_samples)

    for k in range(2, upper_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=5)
        labels = model.fit_predict(X_transformed)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(
            X_transformed,
            labels,
            sample_size=sample_cap,
            random_state=42
        )
        if score > best_score:
            best_score = score
            best_k = k

    return best_k


def _describe_cluster(cluster_df, full_df, roles):
    """Generate a clear business label and plain-English description for a cluster."""
    tags = []
    details = []

    def compare_numeric(col_name, high_label, low_label, unit_prefix="", unit_suffix=""):
        if not col_name or col_name not in full_df.columns:
            return
        series_all = pd.to_numeric(full_df[col_name], errors="coerce").dropna()
        series_grp = pd.to_numeric(cluster_df[col_name], errors="coerce").dropna()
        if len(series_all) == 0 or len(series_grp) == 0:
            return

        overall_mean = series_all.mean()
        group_mean = series_grp.mean()

        if overall_mean != 0:
            ratio = group_mean / overall_mean
            if ratio >= 1.20:
                tags.append(high_label)
            elif ratio <= 0.80:
                tags.append(low_label)

        details.append(
            f"Avg {col_name}: {unit_prefix}{group_mean:,.1f}{unit_suffix}"
        )

    compare_numeric(roles.get("income"), "High Income", "Lower Income")
    compare_numeric(roles.get("spending"), "High Spending", "Low Spending")
    compare_numeric(roles.get("customer_value"), "High Value", "Low Value")
    compare_numeric(roles.get("age"), "Older Demographic", "Younger Demographic", unit_suffix=" yrs")
    compare_numeric(roles.get("tenure"), "Long-Tenure", "Newer Customers")
    compare_numeric(roles.get("purchase_count"), "Frequent Buyers", "Infrequent Buyers")

    if not details:
        for col in roles.get("numeric_features", [])[:2]:
            s = pd.to_numeric(cluster_df[col], errors="coerce").dropna()
            if len(s) > 0:
                details.append(f"Avg {col}: {s.mean():,.1f}")

    if not tags:
        tags.append("Balanced / Core Segment")

    label = " • ".join(tags[:2])
    description = "; ".join(details[:3]) if details else "General customer group"
    return label, description


def segment_customers(data: pd.DataFrame, roles: dict, max_clusters: int = 5) -> pd.DataFrame:
    """Perform unsupervised customer segmentation on datasets without a churn target."""
    result = data.copy()

    numeric_features = [
        col for col in roles.get("numeric_features", [])
        if col in result.columns and result[col].nunique(dropna=True) > 1
    ]

    categorical_features = [
        col for col in roles.get("categorical_features", [])
        if col in result.columns
        and 1 < result[col].nunique(dropna=True) <= 20
    ]

    feature_columns = numeric_features + categorical_features

    if len(result) < 4 or len(feature_columns) == 0:
        result["Cluster_ID"] = 0
        result["Customer_Segment"] = "All Customers (Single Group)"
        result["Segment_Description"] = (
            "Insufficient distinct features or rows for multi-group clustering."
        )
        return result

    transformers = []
    if numeric_features:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ))
    if categorical_features:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ))

    preprocessor = ColumnTransformer(transformers=transformers)
    X_processed = preprocessor.fit_transform(result[feature_columns])

    optimal_k = _choose_optimal_k(X_processed, max_k=max_clusters)

    if optimal_k <= 1:
        result["Cluster_ID"] = 0
        result["Customer_Segment"] = "General Customers"
        result["Segment_Description"] = "Single unified customer group."
        return result

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X_processed)
    result["Cluster_ID"] = cluster_ids

    segment_names = {}
    segment_descriptions = {}

    for cid in sorted(result["Cluster_ID"].unique()):
        cluster_subset = result[result["Cluster_ID"] == cid]
        base_name, desc = _describe_cluster(cluster_subset, result, roles)
        segment_names[cid] = f"Group {cid + 1}: {base_name}"
        segment_descriptions[cid] = desc

    result["Customer_Segment"] = result["Cluster_ID"].map(segment_names)
    result["Segment_Description"] = result["Cluster_ID"].map(segment_descriptions)

    return result