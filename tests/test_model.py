import json
import numpy as np
import pandas as pd
from src.fairness.metrics import fpr, group_report, recall

def test_metrics_without_positives_or_negatives():
    assert np.isnan(recall([0, 0], [1, 0]))
    assert np.isnan(fpr([1, 1], [1, 0]))

def test_group_counts_and_small_flag(cfg):
    audit = pd.DataFrame({"g": ["a"] * 40 + ["b"] * 5})
    y = np.tile([0, 1, 0, 1, 1], 9)
    table, gaps = group_report(y, y * 0.5, y, audit, cfg)
    assert list(table.n) == [40, 5]
    assert list(table.small_group) == [False, True]
    assert gaps.recall_gap.iloc[0] == 0

def test_training_outputs(project):
    m = json.loads((project / "reports/metrics.json").read_text())
    assert m["selected_model"] != "dummy"
    for name in ["fairness_by_group.csv", "mitigation.csv", "shap_global.csv",
                 "figures/calibration.png", "figures/shap_bar.png"]:
        assert (project / "reports" / name).stat().st_size > 0
