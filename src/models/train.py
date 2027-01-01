"""Run the whole experiment: audit, split, train, select, test, fairness, SHAP."""
import argparse, json, platform
from datetime import datetime, timezone
from importlib.metadata import version
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from src.config import ROOT, load_config
from src.data.validate import load_raw, quality_report, validate
from src.explainability.shap_reports import explainer_for, global_report
from src.fairness.metrics import group_report
from src.fairness.mitigation import mitigate
from src.features.build_features import build, split_all
from src.models.evaluate import best_threshold, evaluate
from src.models.pipeline import candidates, make_pipeline, preprocessor

def run(cfg, root=ROOT):
    art, rep = root / cfg["artifact_dir"], root / cfg["report_dir"]
    fig = rep / "figures"
    for d in (art, fig):
        d.mkdir(parents=True, exist_ok=True)

    df = load_raw(root / cfg["raw_path"])
    validate(df, cfg)
    summary, miss, groups_table = quality_report(df, cfg)
    miss.rename("percent_missing").to_csv(rep / "missingness.csv")
    groups_table.to_csv(rep / "subgroup_prevalence.csv", index=False)

    X, y, groups, audit = build(df, cfg)
    tr, va, te = split_all(groups, cfg)
    assert not set(groups.iloc[tr]) & set(groups.iloc[te])
    assert not set(groups.iloc[va]) & set(groups.iloc[te])
    assert not set(groups.iloc[tr]) & set(groups.iloc[va])
    summary.update(rows_after_cohort_filter=len(X), train=len(tr), validation=len(va), test=len(te))

    # model selection uses validation PR-AUC only
    fitted, val = {}, {}
    for name, est in candidates(cfg["seed"]).items():
        pipe = make_pipeline(est, list(X.columns), cfg).fit(X.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        val[name] = evaluate(y.iloc[va], p, best_threshold(y.iloc[va], p))
        fitted[name] = pipe
        print(name, "validation PR-AUC", round(val[name]["pr_auc"], 4))
    best = max((n for n in val if n != "dummy"), key=lambda n: val[n]["pr_auc"])

    test, probs = {}, {}
    for name, pipe in fitted.items():
        probs[name] = pipe.predict_proba(X.iloc[te])[:, 1]
        test[name] = evaluate(y.iloc[te], probs[name], val[name]["threshold"])

    # imputation sensitivity (validation only)
    imputation = {}
    for strategy in ("median", "mean", "most_frequent"):
        pipe = make_pipeline(candidates(cfg["seed"])["logistic_regression"],
                             list(X.columns), cfg, strategy).fit(X.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        imputation[strategy] = evaluate(y.iloc[va], p, best_threshold(y.iloc[va], p))["pr_auc"]

    threshold = val[best]["threshold"]
    pred = (probs[best] >= threshold).astype(int)
    by_group, gaps = group_report(y.iloc[te], probs[best], pred, audit.iloc[te], cfg)
    by_group.to_csv(rep / "fairness_by_group.csv", index=False)
    gaps.to_csv(rep / "fairness_gaps.csv", index=False)

    # mitigation: one experiment per attribute; rare values are pooled for the constraint
    rows = []
    for attr in ("race", "gender", "age"):
        s = audit[attr].iloc[tr]
        sizes = s.value_counts()
        s = s.where(s.map(sizes) >= cfg["min_group_size"], "Pooled small groups")
        base_pred, base_score, mit_pred, mit_score = mitigate(
            preprocessor(list(X.columns), cfg["numeric_columns"]),
            X.iloc[tr], y.iloc[tr], s, X.iloc[te], cfg["seed"])
        for label, pr, sc in (("baseline_balanced_lr", base_pred, base_score),
                              ("equalized_odds_lr", mit_pred, mit_score)):
            m = evaluate(y.iloc[te], sc, 0.5)
            m.update(evaluate(y.iloc[te], pr, 0.5) | {"pr_auc": m["pr_auc"], "brier": m["brier"]})
            _, g = group_report(y.iloc[te], sc, pr, audit.iloc[te][[attr]], cfg)
            rows.append({"attribute": attr, "model": label,
                         **{k: m[k] for k in ("pr_auc", "recall", "precision", "specificity")},
                         **g.iloc[0].drop("attribute").to_dict()})
    pd.DataFrame(rows).to_csv(rep / "mitigation.csv", index=False)

    for Display, name in ((PrecisionRecallDisplay, "pr_curve"), (RocCurveDisplay, "roc_curve"),
                          (CalibrationDisplay, "calibration")):
        _, ax = plt.subplots(figsize=(7, 6))
        for model, p in probs.items():
            extra = {"n_bins": 10, "strategy": "quantile"} if name == "calibration" else {}
            Display.from_predictions(y.iloc[te], p, name=model, ax=ax, **extra)
        plt.tight_layout()
        plt.savefig(fig / f"{name}.png", dpi=150)
        plt.close("all")

    background = X.iloc[tr].sample(min(200, len(tr)), random_state=cfg["seed"])
    sample = X.iloc[te].sample(min(cfg["shap_sample"], len(te)), random_state=cfg["seed"])
    global_report(fitted[best], explainer_for(fitted[best], background), sample,
                  fig, rep / "shap_global.csv")

    meta = {
        "model": best, "threshold": threshold, "columns": list(X.columns),
        "numeric_columns": [c for c in cfg["numeric_columns"] if c in X],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": "Readmitted within 30 days of discharge (readmitted == '<30')",
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("scikit-learn", "fairlearn", "shap", "pandas")},
    }
    joblib.dump({"pipeline": fitted[best], "background": background, "meta": meta,
                 # typical values from training data, not a real patient record
                 "example": {c: (int(X[c].iloc[tr].median()) if c in cfg["numeric_columns"]
                                 else X[c].iloc[tr].mode()[0]) for c in X.columns}}, art / "model.joblib")
    (art / "metadata.json").write_text(json.dumps(meta, indent=2))
    (rep / "metrics.json").write_text(json.dumps(
        {"data": summary, "selected_model": best, "validation": val, "test": test,
         "imputation_validation_pr_auc": imputation}, indent=2))
    print("Selected:", best, "| test PR-AUC", round(test[best]["pr_auc"], 4))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    run(load_config(ap.parse_args().config))
