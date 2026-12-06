
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DATASET_PATH = BASE_DIR / "data" / "raw" / "customers.csv"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
ACTIVE_DATASET_FILE = BASE_DIR / "data" / "active_dataset.txt"


def get_active_dataset_path():
    """
    Return the currently activated uploaded dataset.
    Return None when no uploaded dataset is active.
    """

    if not ACTIVE_DATASET_FILE.exists():
        return None

    stored_name = ACTIVE_DATASET_FILE.read_text(
        encoding="utf-8"
    ).strip()

    if not stored_name:
        return None

    # Only allow filenames stored inside the uploads directory.
    if Path(stored_name).name != stored_name:
        raise ValueError("Invalid active dataset reference.")

    dataset_path = UPLOAD_DIR / stored_name

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"The active dataset was not found: {dataset_path}"
        )

    return dataset_path


def set_active_dataset(file_path):
    """
    Activate an uploaded CSV dataset.
    """

    file_path = Path(file_path).resolve()
    upload_dir = UPLOAD_DIR.resolve()

    if file_path.parent != upload_dir:
        raise ValueError(
            "Only datasets stored in the uploads folder can be activated."
        )

    if not file_path.exists():
        raise FileNotFoundError("Uploaded dataset does not exist.")

    if file_path.suffix.lower() != ".csv":
        raise ValueError("Only CSV datasets can be activated.")

    ACTIVE_DATASET_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    ACTIVE_DATASET_FILE.write_text(
        file_path.name,
        encoding="utf-8"
    )


def clear_active_dataset():
    """
    Deactivate the uploaded dataset and return to the original dataset.
    """

    if ACTIVE_DATASET_FILE.exists():
        ACTIVE_DATASET_FILE.unlink()


def load_customer_data(dataset_path=None):
    """
    Load the active uploaded dataset.
    If no upload is active, load the original dataset.
    """

    if dataset_path is not None:
        file_path = Path(dataset_path)
    else:
        file_path = get_active_dataset_path()

        if file_path is None:
            file_path = DEFAULT_DATASET_PATH

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    data = pd.read_csv(
        file_path,
        encoding="utf-8-sig"
    )

    if data.empty:
        raise ValueError("The dataset is empty.")

    if len(data.columns) == 0:
        raise ValueError("The dataset has no columns.")

    return data
