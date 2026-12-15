"""Loading, cleaning, encoding, and group splitting for WM-811K."""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


CLASSES = (
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
    "Random", "Scratch", "Near-full", "none",
)
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: label for label, idx in CLASS_TO_IDX.items()}


class CompatibleUnpickler(pickle.Unpickler):
    """Unpickle WM-811K files saved with legacy pandas module paths."""

    def find_class(self, module, name):
        if module.startswith("pandas.indexes"):
            module = module.replace("pandas.indexes", "pandas.core.indexes", 1)
        return super().find_class(module, name)


def load_wafer_dataframe(data_path):
    """Load a trusted WM-811K pickle using latin1 compatibility handling."""
    path = Path(data_path)
    with path.open("rb") as file:
        dataframe = CompatibleUnpickler(file, encoding="latin1").load()
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("WM-811K pickle must contain a pandas DataFrame")
    return dataframe


def clean_label(value):
    """Normalize a failureType value, returning None for unlabeled samples."""
    if value is None:
        return None
    values = np.asarray(value, dtype=object).reshape(-1)
    if len(values) == 0:
        return None
    label = values[0]
    if pd.isna(label):
        return None
    if isinstance(label, bytes):
        label = label.decode("latin1")
    label = str(label).strip()
    return label if label else None


def prepare_labeled_dataframe(dataframe):
    """Remove unlabeled rows and add the fixed nine-class integer encoding."""
    result = dataframe.copy()
    result["label"] = result["failureType"].apply(clean_label)
    result = result.loc[result["label"].notna()].copy()
    result["label_id"] = result["label"].map(CLASS_TO_IDX)
    if result["label_id"].isna().any():
        unknown = sorted(result.loc[result["label_id"].isna(), "label"].unique())
        raise ValueError(f"Unknown failure labels: {unknown}")
    result["label_id"] = result["label_id"].astype(int)
    return result.reset_index(drop=True)


def split_by_lot(labeled_df, random_state=42):
    """Split by lot into approximately 70/15/15 without lot overlap."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
    train_idx, temp_idx = next(
        splitter.split(labeled_df, groups=labeled_df["lotName"])
    )
    train_df = labeled_df.iloc[train_idx].reset_index(drop=True)
    temp_df = labeled_df.iloc[temp_idx].reset_index(drop=True)

    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    val_idx, test_idx = next(splitter2.split(temp_df, groups=temp_df["lotName"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    train_lots = set(train_df["lotName"])
    val_lots = set(val_df["lotName"])
    test_lots = set(test_df["lotName"])
    if not train_lots.isdisjoint(val_lots | test_lots) or not val_lots.isdisjoint(test_lots):
        raise RuntimeError("Group split produced overlapping lots")
    return train_df, val_df, test_df


def load_and_split(data_path, random_state=42):
    """Load WM-811K, clean labels, encode classes, and split by lot."""
    labeled_df = prepare_labeled_dataframe(load_wafer_dataframe(data_path))
    return (labeled_df,) + split_by_lot(labeled_df, random_state=random_state)
