import csv
import uuid
from pathlib import Path

import pandas as pd
from werkzeug.utils import secure_filename

from src.column_mapper import coerce_numeric_columns, detect_column_roles


def list_uploaded_datasets(upload_dir, active_path=None):
    upload_dir = Path(upload_dir)
    if not upload_dir.exists():
        return []

    active_resolved = Path(active_path).resolve() if active_path else None
    datasets = []

    for file_path in sorted(
        upload_dir.glob("*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    ):
        datasets.append({
            "stored_name": file_path.name,
            "display_name": file_path.name.split("_", 2)[-1]
            if file_path.name.startswith("dataset_") and len(file_path.name.split("_", 2)) == 3
            else file_path.name,
            "file_size_kb": round(file_path.stat().st_size / 1024, 2),
            "is_active": active_resolved is not None and file_path.resolve() == active_resolved
        })

    return datasets


def inspect_and_store_dataset(uploaded_file, upload_dir):
    if not uploaded_file or not uploaded_file.filename:
        raise ValueError("Please select a CSV file.")

    original_name = secure_filename(uploaded_file.filename)

    if not original_name.lower().endswith(".csv"):
        raise ValueError("Only CSV files are supported.")

    upload_dir = Path(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    unique_name = f"dataset_{uuid.uuid4().hex[:10]}_{original_name}"
    file_path = upload_dir / unique_name

    uploaded_file.save(file_path)

    try:
        if file_path.stat().st_size == 0:
            raise ValueError("The uploaded file is empty.")

        with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            headers = next(reader, None)

        if not headers:
            raise ValueError("The CSV file does not contain column headers.")

        if any(not str(column).strip() for column in headers):
            raise ValueError("The dataset contains empty column names.")

        normalized_headers = [
            str(column).strip().casefold()
            for column in headers
        ]

        if len(normalized_headers) != len(set(normalized_headers)):
            raise ValueError("The dataset contains duplicate column names.")

        data = pd.read_csv(file_path, encoding="utf-8-sig")

        if data.empty:
            raise ValueError("The dataset does not contain any records.")

        if len(data.columns) != len(headers):
            raise ValueError("The dataset contains inconsistent columns.")

        missing_values = []
        for column in data.columns:
            missing_count = int(data[column].isna().sum())
            missing_values.append({
                "column": str(column),
                "missing": missing_count,
                "percentage": round(missing_count / len(data) * 100, 2)
            })

        cleaned = coerce_numeric_columns(data)

        numeric_columns = cleaned.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_columns = cleaned.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()

        preview_data = data.head(10).astype(object)
        preview_data = preview_data.where(pd.notna(preview_data), "")
        preview = preview_data.to_dict(orient="records")

        dataset_info = {
            "columns": [str(column) for column in data.columns],
            "numeric_columns": [str(column) for column in numeric_columns],
            "categorical_columns": [str(column) for column in categorical_columns]
        }

        column_roles = detect_column_roles(dataset_info, data=cleaned)

        return {
            "file_name": original_name,
            "stored_name": unique_name,
            "file_path": str(file_path),
            "file_size": round(file_path.stat().st_size / 1024, 2),
            "total_records": len(data),
            "total_columns": len(data.columns),
            "duplicate_records": int(data.duplicated().sum()),
            "missing_values": missing_values,
            "total_missing": int(data.isna().sum().sum()),
            "numeric_columns": [str(column) for column in numeric_columns],
            "categorical_columns": [str(column) for column in categorical_columns],
            "column_roles": column_roles,
            "columns": [str(column) for column in data.columns],
            "preview": preview
        }

    except Exception:
        if file_path.exists():
            file_path.unlink()
        raise