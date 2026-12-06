from io import BytesIO
from pathlib import Path
import pandas as pd
from flask import Flask, redirect, render_template, request, send_file, url_for

from src.analysis_engine import prepare_dataset_analysis
from src.customer_analysis import get_activity_summary
from src.data_loader import (
    DEFAULT_DATASET_PATH,
    clear_active_dataset,
    get_active_dataset_path,
    load_customer_data,
    set_active_dataset
)
from src.dataset_manager import (
    inspect_and_store_dataset,
    list_uploaded_datasets
)

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# Lightweight in-memory cache so switching pages doesn't re-run ML training every click
_ANALYSIS_CACHE = {
    "key": None,
    "data": None,
    "profile": None
}


def get_analyzed_dataset():
    active_path = get_active_dataset_path()
    target_path = Path(active_path) if active_path else DEFAULT_DATASET_PATH

    if not target_path.exists():
        raise FileNotFoundError(f"Dataset not found: {target_path}")

    stat = target_path.stat()
    cache_key = (str(target_path.resolve()), stat.st_mtime_ns, stat.st_size)

    if _ANALYSIS_CACHE["key"] == cache_key and _ANALYSIS_CACHE["data"] is not None:
        return _ANALYSIS_CACHE["data"].copy(), _ANALYSIS_CACHE["profile"]

    raw_data = load_customer_data(target_path)
    analyzed_df, profile = prepare_dataset_analysis(raw_data)

    _ANALYSIS_CACHE["key"] = cache_key
    _ANALYSIS_CACHE["data"] = analyzed_df.copy()
    _ANALYSIS_CACHE["profile"] = profile

    return analyzed_df, profile


def _safe_mean(df, col):
    if not col or col not in df.columns:
        return None
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(series) == 0:
        return None
    return round(float(series.mean()), 2)


def _safe_sum(df, col):
    if not col or col not in df.columns:
        return None
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(series) == 0:
        return None
    return round(float(series.sum()), 2)


def _build_dashboard_analytics(df, profile):
    """Build dynamic KPIs, distributions, and chart payloads tailored to the active dataset."""
    roles = profile["column_roles"]
    has_churn = profile.get("has_churn", False)

    kpis = [
        {
            "label": "Total Customers",
            "value": f"{len(df):,}",
            "subtext": f"{profile['total_columns']} dataset columns"
        }
    ]

    charts = []

    if has_churn:
        actual_churned = int((df["Churned"] == 1).sum()) if "Churned" in df.columns else 0
        predicted_churn = int((df["Predicted_Churn"] == 1).sum()) if "Predicted_Churn" in df.columns else 0
        high_risk = int((df["Risk_Level"] == "High").sum()) if "Risk_Level" in df.columns else 0
        medium_risk = int((df["Risk_Level"] == "Medium").sum()) if "Risk_Level" in df.columns else 0
        low_risk = int((df["Risk_Level"] == "Low").sum()) if "Risk_Level" in df.columns else 0
        churn_rate = round((actual_churned / len(df)) * 100, 1) if len(df) > 0 else 0.0

        kpis.extend([
            {
                "label": "Recorded Churned",
                "value": f"{actual_churned:,}",
                "subtext": f"{churn_rate}% historical churn rate"
            },
            {
                "label": "High-Risk Customers",
                "value": f"{high_risk:,}",
                "subtext": "Churn probability >= 70%"
            },
            {
                "label": "Predicted Churn",
                "value": f"{predicted_churn:,}",
                "subtext": f"{medium_risk:,} medium-risk customers"
            }
        ])

        charts.append({
            "id": "riskChart",
            "title": "Churn Risk Classification",
            "subtitle": "Distribution across High, Medium, and Low risk tiers",
            "type": "doughnut",
            "labels": ["High Risk", "Medium Risk", "Low Risk"],
            "values": [high_risk, medium_risk, low_risk],
            "colors": ["#dc2626", "#f59e0b", "#16a34a"]
        })

        charts.append({
            "id": "churnTargetChart",
            "title": "Recorded Churn vs. Retained",
            "subtitle": f"Target column: {profile['target_column']}",
            "type": "bar",
            "labels": ["Retained (0)", "Churned (1)"],
            "values": [len(df) - actual_churned, actual_churned],
            "colors": ["#2563eb", "#dc2626"]
        })
    else:
        num_segments = int(df["Customer_Segment"].nunique()) if "Customer_Segment" in df.columns else 0
        high_priority = int((df["Priority_Level"] == "High").sum()) if "Priority_Level" in df.columns else 0

        kpis.append({
            "label": "Customer Segments",
            "value": str(num_segments),
            "subtext": "Unsupervised K-Means clusters"
        })

        avg_income = _safe_mean(df, roles.get("income"))
        if avg_income is not None:
            kpis.append({
                "label": f"Avg {roles['income']}",
                "value": f"{avg_income:,.1f}",
                "subtext": "Across active records"
            })

        avg_spending = _safe_mean(df, roles.get("spending"))
        if avg_spending is not None:
            kpis.append({
                "label": f"Avg {roles['spending']}",
                "value": f"{avg_spending:,.1f}",
                "subtext": "Behavioral spending metric"
            })

        avg_age = _safe_mean(df, roles.get("age"))
        if avg_age is not None and len(kpis) < 4:
            kpis.append({
                "label": "Average Age",
                "value": f"{avg_age:.1f} yrs",
                "subtext": "Customer demographic mean"
            })

        if len(kpis) < 4:
            kpis.append({
                "label": "High-Priority Customers",
                "value": f"{high_priority:,}",
                "subtext": "Top spending & value tier"
            })

        if "Customer_Segment" in df.columns:
            seg_counts = df["Customer_Segment"].value_counts()
            charts.append({
                "id": "segmentChart",
                "title": "Customer Segment Distribution",
                "subtitle": "Automatically discovered customer groups",
                "type": "doughnut",
                "labels": [str(k) for k in seg_counts.index.tolist()],
                "values": [int(v) for v in seg_counts.values.tolist()],
                "colors": ["#2563eb", "#16a34a", "#f59e0b", "#8b5cf6", "#ec4899"]
            })

    # Optional demographic / numeric charts based on available roles
    gender_col = roles.get("gender")
    if gender_col and gender_col in df.columns:
        g_counts = df[gender_col].fillna("Unknown").astype(str).value_counts().head(6)
        charts.append({
            "id": "genderChart",
            "title": f"{gender_col} Breakdown",
            "subtitle": "Demographic composition",
            "type": "bar",
            "labels": [str(k) for k in g_counts.index.tolist()],
            "values": [int(v) for v in g_counts.values.tolist()],
            "colors": ["#3b82f6", "#ec4899", "#64748b", "#10b981"]
        })

    contract_col = roles.get("contract")
    if contract_col and contract_col in df.columns:
        c_counts = df[contract_col].fillna("Unknown").astype(str).value_counts().head(6)
        charts.append({
            "id": "contractChart",
            "title": f"{contract_col} Distribution",
            "subtitle": "Plan / contract breakdown",
            "type": "bar",
            "labels": [str(k) for k in c_counts.index.tolist()],
            "values": [int(v) for v in c_counts.values.tolist()],
            "colors": ["#2563eb", "#0ea5e9", "#6366f1", "#14b8a6"]
        })

    income_col = roles.get("income")
    spending_col = roles.get("spending")
    if income_col and spending_col and income_col in df.columns and spending_col in df.columns:
        scatter_df = df[[income_col, spending_col]].apply(pd.to_numeric, errors="coerce").dropna().head(300)
        if len(scatter_df) > 0:
            charts.append({
                "id": "incomeSpendingChart",
                "title": f"{income_col} vs. {spending_col}",
                "subtitle": "Customer purchasing power vs. spending behavior",
                "type": "scatter",
                "xLabel": income_col,
                "yLabel": spending_col,
                "points": [
                    {"x": float(row[income_col]), "y": float(row[spending_col])}
                    for _, row in scatter_df.iterrows()
                ]
            })

    segment_summary = []
    if not has_churn and "Customer_Segment" in df.columns:
        for seg_name, grp in df.groupby("Customer_Segment"):
            desc = grp["Segment_Description"].iloc[0] if "Segment_Description" in grp.columns else ""
            segment_summary.append({
                "name": seg_name,
                "count": len(grp),
                "percentage": round(len(grp) / len(df) * 100, 1),
                "description": desc
            })

    return {
        "kpis": kpis,
        "charts": charts[:4],
        "segment_summary": segment_summary
    }


def _select_customer_table_columns(df, profile):
    """Select the cleanest, most informative columns for the Customers directory."""
    roles = profile["column_roles"]
    has_churn = profile.get("has_churn", False)

    selected = []
    candidates = [
        roles.get("customer_id"),
        roles.get("age"),
        roles.get("gender"),
        *roles.get("location_columns", [])[:2],
        roles.get("income"),
        roles.get("spending"),
        roles.get("customer_value"),
        roles.get("monthly_charges"),
        roles.get("tenure"),
        roles.get("contract"),
        roles.get("purchase_count"),
        roles.get("purchase_recency"),
    ]

    for col in candidates:
        if col and col in df.columns and col not in selected:
            selected.append(col)

    # If very few semantic columns matched, add up to 4 raw feature columns
    if len(selected) < 3:
        for col in (roles.get("numeric_features", []) + roles.get("categorical_features", [])):
            if col in df.columns and col not in selected:
                selected.append(col)
            if len(selected) >= 5:
                break

    if has_churn:
        for col in ["Churn_Probability", "Risk_Level", "Priority_Level"]:
            if col in df.columns and col not in selected:
                selected.append(col)
    else:
        for col in ["Customer_Segment", "Priority_Level"]:
            if col in df.columns and col not in selected:
                selected.append(col)

    return selected[:8]


@app.route("/upload-dataset", methods=["POST"])
def upload_dataset():
    try:
        uploaded_file = request.files.get("dataset_file")
        result = inspect_and_store_dataset(uploaded_file, UPLOAD_DIR)
        set_active_dataset(result["file_path"])
        _ANALYSIS_CACHE["key"] = None
        return redirect(url_for("home", uploaded="success"))
    except Exception as exception:
        return redirect(url_for("home", upload_error=str(exception)))


@app.route("/datasets", methods=["GET", "POST"])
def dataset_manager_page():
    result = None
    error = None

    if request.method == "POST":
        try:
            uploaded_file = request.files.get("dataset_file")
            result = inspect_and_store_dataset(uploaded_file, UPLOAD_DIR)
            if request.form.get("activate_now") == "1":
                set_active_dataset(result["file_path"])
                _ANALYSIS_CACHE["key"] = None
                return redirect(url_for("home", uploaded="success"))
        except Exception as exception:
            error = str(exception)

    active_path = get_active_dataset_path()
    uploaded_datasets = list_uploaded_datasets(UPLOAD_DIR, active_path=active_path)

    return render_template(
        "dataset_manager.html",
        result=result,
        error=error,
        uploaded_datasets=uploaded_datasets,
        active_dataset_name=active_path.name if active_path else "Original customers.csv"
    )


@app.route("/datasets/activate/<stored_name>", methods=["POST"])
def activate_existing_dataset(stored_name):
    try:
        target_file = UPLOAD_DIR / Path(stored_name).name
        set_active_dataset(target_file)
        _ANALYSIS_CACHE["key"] = None
        return redirect(url_for("home", uploaded="success"))
    except Exception as exception:
        return redirect(url_for("home", upload_error=str(exception)))


@app.route("/datasets/reset", methods=["POST"])
def reset_default_dataset():
    clear_active_dataset()
    _ANALYSIS_CACHE["key"] = None
    return redirect(url_for("home", uploaded="success"))


@app.errorhandler(413)
def file_too_large(error):
    return redirect(
        url_for(
            "home",
            upload_error="File is too large. Please upload a CSV file smaller than 50 MB."
        )
    ), 413


@app.route("/")
def home():
    summary = {
        "available": False,
        "active": 0,
        "cooling_down": 0,
        "inactive": 0,
        "dormant": 0,
        "unknown": 0
    }

    active_dataset = get_active_dataset_path()
    active_dataset_name = (
        active_dataset.name if active_dataset else "Original customers.csv"
    )

    upload_success = request.args.get("uploaded") == "success"
    upload_error = request.args.get("upload_error")

    try:
        data, profile = get_analyzed_dataset()
        summary = get_activity_summary(data)
        analytics = _build_dashboard_analytics(data, profile)

        # Show clean original columns + key generated columns in preview
        preview_cols = ["Customer_Reference"] + profile["columns"][:7]
        if profile.get("has_churn"):
            preview_cols += ["Churn_Probability", "Risk_Level"]
        elif "Customer_Segment" in data.columns:
            preview_cols += ["Customer_Segment"]
        preview_cols = [c for c in dict.fromkeys(preview_cols) if c in data.columns]

        customer_preview = data[preview_cols].head(8).fillna("").to_dict(orient="records")

        return render_template(
            "index.html",
            profile=profile,
            analytics=analytics,
            summary=summary,
            customer_preview=customer_preview,
            active_dataset_name=active_dataset_name,
            upload_success=upload_success,
            upload_error=upload_error,
            error=None
        )

    except Exception as exception:
        return render_template(
            "index.html",
            profile=None,
            analytics={"kpis": [], "charts": [], "segment_summary": []},
            summary=summary,
            customer_preview=[],
            active_dataset_name=active_dataset_name,
            upload_success=upload_success,
            upload_error=upload_error,
            error=str(exception)
        )


@app.route("/customers")
def customers_page():
    try:
        data, profile = get_analyzed_dataset()
        has_churn = profile.get("has_churn", False)

        search = request.args.get("search", "").strip()
        selected_filter = request.args.get("filter", "All")
        sort_by = request.args.get("sort", "default")
        page = max(1, request.args.get("page", 1, type=int) or 1)
        page_size = 20

        # Build context-aware filter dropdown options
        if has_churn and "Risk_Level" in data.columns:
            filter_label = "Risk Level"
            filter_column = "Risk_Level"
            filter_options = ["All", "High", "Medium", "Low"]
        elif "Customer_Segment" in data.columns:
            filter_label = "Customer Segment"
            filter_column = "Customer_Segment"
            filter_options = ["All"] + sorted(data["Customer_Segment"].dropna().unique().tolist())
        elif "Customer_Status" in data.columns and (data["Customer_Status"] != "Not Available").any():
            filter_label = "Activity Status"
            filter_column = "Customer_Status"
            filter_options = ["All", "Active", "Cooling Down", "Inactive", "Dormant"]
        else:
            filter_label = "Priority Level"
            filter_column = "Priority_Level"
            filter_options = ["All", "High", "Medium", "Low"]

        if selected_filter != "All" and filter_column in data.columns:
            data = data[data[filter_column].astype(str) == selected_filter]

        # Universal search across Customer_Reference, customer_id, categorical & segment columns
        if search:
            roles = profile["column_roles"]
            search_cols = [
                col for col in dict.fromkeys([
                    "Customer_Reference",
                    roles.get("customer_id"),
                    "Customer_Segment",
                    "Risk_Level",
                    "Priority_Level",
                    *roles.get("categorical_features", [])
                ])
                if col and col in data.columns
            ]
            searchable = data[search_cols].fillna("").astype(str)
            matches = searchable.apply(
                lambda col: col.str.contains(search, case=False, regex=False)
            ).any(axis=1)
            data = data[matches]

        if sort_by == "priority" and "Priority_Score" in data.columns:
            data = data.sort_values("Priority_Score", ascending=False)
        elif sort_by == "churn" and "Churn_Probability" in data.columns:
            data = data.sort_values("Churn_Probability", ascending=False)
        else:
            data = data.sort_values("Customer_Reference", ascending=True)

        display_columns = _select_customer_table_columns(data, profile)

        total_customers = len(data)
        total_pages = max(1, (total_customers + page_size - 1) // page_size)
        page = min(page, total_pages)
        start = (page - 1) * page_size

        customers = data.iloc[start:start + page_size].fillna("").to_dict(orient="records")

        return render_template(
            "customers.html",
            customers=customers,
            display_columns=display_columns,
            profile=profile,
            total_customers=total_customers,
            total_pages=total_pages,
            page=page,
            search=search,
            selected_filter=selected_filter,
            filter_label=filter_label,
            filter_options=filter_options,
            sort_by=sort_by,
            error=None
        )

    except Exception as exception:
        return render_template(
            "customers.html",
            customers=[],
            display_columns=[],
            profile=None,
            total_customers=0,
            total_pages=1,
            page=1,
            search="",
            selected_filter="All",
            filter_label="Filter",
            filter_options=["All"],
            sort_by="default",
            error=str(exception)
        )


@app.route("/customers/<reference>")
def customer_profile(reference):
    try:
        data, profile = get_analyzed_dataset()
        matches = data[data["Customer_Reference"] == reference]
        if matches.empty:
            return "Customer not found", 404

        row = matches.iloc[0]
        roles = profile["column_roles"]

        def build_section(title, col_list):
            items = []
            for col in col_list:
                if col and col in data.columns:
                    val = row[col]
                    if pd.notna(val) and str(val).strip() != "":
                        items.append({"label": col, "value": val})
            return {"title": title, "items": items}

        demographic_cols = [
            roles.get("customer_id"),
            roles.get("age"),
            roles.get("gender"),
            *roles.get("location_columns", []),
            roles.get("tenure"),
            roles.get("contract"),
            roles.get("date")
        ]
        financial_cols = [
            roles.get("income"),
            roles.get("spending"),
            roles.get("customer_value"),
            roles.get("monthly_charges"),
            roles.get("purchase_count"),
            roles.get("purchase_recency"),
            roles.get("engagement")
        ]

        used_cols = set(
            [c for c in demographic_cols + financial_cols if c]
            + [
                "Customer_Reference", "Churned", "Customer_Status",
                "Churn_Probability", "Churn_Probability_Percentage",
                "Predicted_Churn", "Risk_Level", "Engagement_Level",
                "Engagement_Indicators", "Indicator_Count",
                "Retention_Recommendations", "Priority_Score",
                "Priority_Level", "Cluster_ID", "Customer_Segment",
                "Segment_Description", "Analysis_Type"
            ]
        )

        other_cols = [col for col in profile["columns"] if col not in used_cols]

        sections = [
            s for s in [
                build_section("Identity & Demographics", list(dict.fromkeys(demographic_cols))),
                build_section("Spending, Value & Activity", list(dict.fromkeys(financial_cols))),
                build_section("Additional Dataset Attributes", other_cols)
            ]
            if s["items"]
        ]

        customer_dict = row.fillna("").to_dict()

        return render_template(
            "customer_profile.html",
            customer=customer_dict,
            profile=profile,
            sections=sections
        )

    except Exception as exception:
        return str(exception), 500


@app.route("/retention")
def retention_page():
    try:
        data, profile = get_analyzed_dataset()
        has_churn = profile.get("has_churn", False)
        roles = profile["column_roles"]

        high_priority = int((data["Priority_Level"] == "High").sum()) if "Priority_Level" in data.columns else 0

        if has_churn:
            high_risk = int((data["Risk_Level"] == "High").sum())
            medium_risk = int((data["Risk_Level"] == "Medium").sum())
            low_risk = int((data["Risk_Level"] == "Low").sum())
            validation_auc = data.attrs.get("model_validation_auc")
            summary_cards = [
                {"label": "Total Customers", "value": f"{len(data):,}"},
                {"label": "High Churn Risk", "value": f"{high_risk:,}"},
                {"label": "Medium Churn Risk", "value": f"{medium_risk:,}"},
                {"label": "High Priority Actions", "value": f"{high_priority:,}"}
            ]
            context_cols = [
                col for col in [
                    roles.get("customer_id"),
                    roles.get("contract"),
                    roles.get("tenure"),
                    roles.get("customer_value") or roles.get("monthly_charges") or roles.get("purchase_recency")
                ]
                if col and col in data.columns
            ][:2]
        else:
            num_segments = int(data["Customer_Segment"].nunique()) if "Customer_Segment" in data.columns else 0
            validation_auc = None
            summary_cards = [
                {"label": "Total Customers", "value": f"{len(data):,}"},
                {"label": "Discovered Segments", "value": str(num_segments)},
                {"label": "High Priority Customers", "value": f"{high_priority:,}"}
            ]
            avg_spd = _safe_mean(data, roles.get("spending") or roles.get("customer_value"))
            if avg_spd is not None:
                col_title = roles.get("spending") or roles.get("customer_value")
                summary_cards.append({"label": f"Avg {col_title}", "value": f"{avg_spd:,.1f}"})

            context_cols = [
                col for col in [
                    roles.get("customer_id"),
                    roles.get("income"),
                    roles.get("spending") or roles.get("customer_value"),
                    roles.get("age")
                ]
                if col and col in data.columns
            ][:3]

        customers = data.head(100).fillna("").to_dict(orient="records")

        return render_template(
            "retention.html",
            customers=customers,
            profile=profile,
            has_churn=has_churn,
            summary_cards=summary_cards,
            context_cols=context_cols,
            validation_auc=validation_auc,
            total_customers=len(data),
            error=None
        )

    except Exception as exception:
        return render_template(
            "retention.html",
            customers=[],
            profile=None,
            has_churn=False,
            summary_cards=[],
            context_cols=[],
            validation_auc=None,
            total_customers=0,
            error=str(exception)
        )


@app.route("/retention/export")
def export_retention():
    try:
        data, profile = get_analyzed_dataset()
        export_df = data.copy()

        if "Retention_Recommendations" in export_df.columns:
            export_df["Retention_Recommendations"] = export_df["Retention_Recommendations"].apply(
                lambda items: "; ".join(items) if isinstance(items, list) else str(items)
            )
        if "Engagement_Indicators" in export_df.columns:
            export_df["Engagement_Indicators"] = export_df["Engagement_Indicators"].apply(
                lambda items: "; ".join(items) if isinstance(items, list) else str(items)
            )

        output = BytesIO()
        export_df.to_csv(output, index=False)
        output.seek(0)

        filename = (
            "reconnect_retention_intelligence.csv"
            if profile.get("has_churn")
            else "reconnect_customer_segmentation_report.csv"
        )

        return send_file(
            output,
            mimetype="text/csv",
            as_attachment=True,
            download_name=filename
        )

    except Exception as exception:
        return str(exception), 500


if __name__ == "__main__":
    app.run(debug=True)