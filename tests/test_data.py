import pytest
from src.data.validate import load_raw, validate
from src.features.build_features import build, icd_group, split_all
from tests import synthetic

@pytest.fixture
def df(tmp_path):
    synthetic.make(500).to_csv(tmp_path / "d.csv", index=False)
    return load_raw(tmp_path / "d.csv")

def test_missing_markers_and_real_none(df):
    assert df.weight.isna().all()
    assert "None" in set(df.A1Cresult)

def test_bad_target_rejected(df, cfg):
    df.loc[0, "readmitted"] = "maybe"
    with pytest.raises(ValueError):
        validate(df, cfg)

def test_target_mapping_and_no_leakage(df, cfg):
    X, y, _, _ = build(df, cfg)
    kept = df[~df.discharge_disposition_id.isin(cfg["excluded_discharge_ids"])]
    assert list(y) == [int(v == "<30") for v in kept.readmitted]
    for col in ["readmitted", "patient_nbr", "encounter_id", "race", "gender", "age", "weight"]:
        assert col not in X

def test_no_patient_overlap(df, cfg):
    _, _, groups, _ = build(df, cfg)
    a, b, c = (set(groups.iloc[i]) for i in split_all(groups, cfg))
    assert not (a & b or a & c or b & c)

@pytest.mark.parametrize("code,group", [("250.83", "Diabetes"), ("428", "Circulatory"),
    ("786", "Respiratory"), ("V57", "Other"), (None, "Missing")])
def test_icd_groups(code, group):
    assert icd_group(code) == group
