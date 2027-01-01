"""Target, cohort filter, leakage-safe feature matrix and patient-grouped split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def icd_group(code):
    """Group raw ICD-9 diagnosis codes into broad families."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code[0] in "VE":
        return "Other"
    n = float(code)
    if int(n) == 250:
        return "Diabetes"
    for name, lo, hi, extra in [
        ("Circulatory", 390, 459, 785), ("Respiratory", 460, 519, 786),
        ("Digestive", 520, 579, 787), ("Genitourinary", 580, 629, 788),
        ("Neoplasms", 140, 239, None), ("Musculoskeletal", 710, 739, None),
        ("Injury", 800, 999, None)]:
        if lo <= int(n) <= hi or int(n) == extra:
            return name
    return "Other"

def build(df, cfg):
    """Return X, y, patient groups and a separate audit frame."""
    df = df[~df["discharge_disposition_id"].isin(cfg["excluded_discharge_ids"])]
    df = df.reset_index(drop=True)
    y = (df[cfg["target_column"]] == cfg["positive_value"]).astype(int)
    groups = df[cfg["group_column"]]
    audit = df[cfg["sensitive_columns"]].fillna("Missing").astype(str)
    drop = cfg["id_columns"] + [cfg["target_column"]] + cfg["drop_columns"]
    if not cfg["use_sensitive_as_features"]:
        drop += cfg["sensitive_columns"]
    X = df.drop(columns=drop, errors="ignore").copy()
    for c in ("diag_1", "diag_2", "diag_3"):
        if c in X:
            X[c] = X[c].map(icd_group)
    numeric = [c for c in cfg["numeric_columns"] if c in X]
    for c in X.columns.difference(numeric):
        X[c] = X[c].astype(object).where(X[c].notna(), "Missing").astype(str)
    return X, y, groups, audit

def group_split(groups, size, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed)
    a, b = next(splitter.split(np.zeros(len(groups)), groups=groups))
    return a, b

def split_all(groups, cfg):
    """train / validation / test positions with no patient in two parts."""
    rest, test = group_split(groups, cfg["test_size"], cfg["seed"])
    tr, va = group_split(groups.iloc[rest], cfg["validation_size"], cfg["seed"])
    return rest[tr], rest[va], test
