"""Subgroup metrics with counts and bootstrap intervals."""
import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, count, false_positive_rate, selection_rate
from sklearn.metrics import precision_score, recall_score

def recall(y, pred):
    y = np.asarray(y)
    return recall_score(y, pred) if (y == 1).any() else np.nan

def fpr(y, pred):
    y = np.asarray(y)
    return false_positive_rate(y, pred) if (y == 0).any() else np.nan

def precision(y, pred):
    pred = np.asarray(pred)
    return precision_score(y, pred, zero_division=0) if (pred == 1).any() else np.nan

METRICS = {"n": count, "selection_rate": selection_rate, "recall": recall,
           "fpr": fpr, "precision": precision}

def bootstrap_ci(values, n, seed):
    rng = np.random.default_rng(seed)
    if len(values) == 0:
        return np.nan, np.nan
    # a proportion resampled with replacement follows a binomial distribution
    draws = rng.binomial(len(values), values.mean(), n) / len(values)
    return tuple(np.quantile(draws, [0.025, 0.975]))

def group_report(y, p, pred, audit, cfg):
    y, p, pred = np.asarray(y), np.asarray(p), np.asarray(pred)
    rows, gaps = [], []
    for attr in audit.columns:
        s = audit[attr].to_numpy()
        frame = MetricFrame(metrics=METRICS, y_true=y, y_pred=pred, sensitive_features=s).by_group
        for group, r in frame.iterrows():
            m = s == group
            lo, hi = bootstrap_ci(pred[m & (y == 1)], cfg["bootstrap_samples"], cfg["seed"])
            rows.append({"attribute": attr, "group": group, **r.to_dict(),
                         "positives": int(y[m].sum()),
                         "recall_ci_low": lo, "recall_ci_high": hi,
                         "mean_predicted": p[m].mean(), "observed_rate": y[m].mean(),
                         "small_group": bool(m.sum() < cfg["min_group_size"])})
        big = frame[frame["n"] >= cfg["min_group_size"]]
        gap = lambda c: float(big[c].max() - big[c].min())
        gaps.append({"attribute": attr, "recall_gap": gap("recall"), "fpr_gap": gap("fpr"),
                     "selection_gap": gap("selection_rate"),
                     "equalized_odds_diff": max(gap("recall"), gap("fpr"))})
    return pd.DataFrame(rows), pd.DataFrame(gaps)
