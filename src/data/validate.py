"""Load raw data, check it and write the data-quality report."""
import pandas as pd

def load_raw(path):
    # 'None' in A1Cresult / max_glu_serum means "test not done", so it is a real category.
    df = pd.read_csv(path, keep_default_na=False, na_values=["?", ""], low_memory=False)
    # ucimlrepo writes those categories as empty cells
    for c in ("A1Cresult", "max_glu_serum"):
        if c in df:
            df[c] = df[c].fillna("None")
    return df

def validate(df, cfg):
    need = set(cfg["id_columns"] + cfg["sensitive_columns"] + cfg["numeric_columns"]
               + [cfg["target_column"], "discharge_disposition_id"])
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    bad = set(df[cfg["target_column"]].dropna().unique()) - {"<30", ">30", "NO"}
    if bad or df[cfg["target_column"]].isna().any():
        raise ValueError(f"Unexpected target values: {bad}")
    if df["encounter_id"].duplicated().any():
        raise ValueError("Duplicate encounter_id")

def quality_report(df, cfg):
    y = (df[cfg["target_column"]] == cfg["positive_value"]).astype(int)
    per_patient = df[cfg["group_column"]].value_counts()
    miss = df.isna().mean().mul(100).round(2).sort_values(ascending=False)
    groups = []
    for col in cfg["sensitive_columns"]:
        g = y.groupby(df[col].fillna("Missing")).agg(["size", "mean"]).reset_index()
        g.columns = ["group", "n", "readmit_rate"]
        g.insert(0, "attribute", col)
        groups.append(g)
    summary = {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "patients": int(per_patient.size),
        "patients_with_repeat_encounters": int((per_patient > 1).sum()),
        "positive_rate": float(y.mean()),
    }
    return summary, miss[miss > 0], pd.concat(groups, ignore_index=True)
