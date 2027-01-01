import numpy as np
import pandas as pd
from src.models.robustness import fairness_intervals, run

def test_intervals_contain_estimate(cfg):
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 2, 400), rng.integers(0, 2, 400)
    audit = pd.DataFrame({"g": rng.choice(["a", "b"], 400)})
    table, gaps = fairness_intervals(y, pred, audit, pd.Series(rng.integers(0, 200, 400)), cfg)
    assert ((table.recall_low <= table.recall) & (table.recall <= table.recall_high)).all()
    assert set(gaps.metric) == {"recall", "fpr", "precision"}

def test_robustness_outputs(project, cfg):
    run(cfg, project)
    folds = pd.read_csv(project / "reports/robustness/cv_folds.csv")
    assert len(folds) == 15
