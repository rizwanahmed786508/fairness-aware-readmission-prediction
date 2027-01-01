"""Feature ablation with patient-grouped 5-fold CV, patient-level bootstrap intervals
for fairness metrics and per-group calibration."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GroupKFold

from src.config import ROOT, load_config
from src.data.validate import load_raw, validate
from src.explainability.shap_reports import explainer_for, shap_matrix
from src.features.build_features import build, group_split
from src.models.evaluate import best_threshold, evaluate
from src.models.pipeline import candidates, make_pipeline

SETTINGS = {
    "all_features": [],
    "no_payer_code": ["payer_code"],
    "no_payer_no_discharge": ["payer_code", "discharge_disposition_id"],
}
METRICS = ("recall", "fpr", "precision")

def cross_validate(X, y, groups, cfg, folds=5):
    """Out-of-fold predictions. Each threshold comes only from that fold's training data."""
    prob, pred = np.zeros(len(y)), np.zeros(len(y), dtype=int)
    rows, shap_mean = [], None
    for k, (tr, te) in enumerate(GroupKFold(folds).split(X, y, groups)):
        fit, val = group_split(groups.iloc[tr], cfg["validation_size"], cfg["seed"])
        fit, val = tr[fit], tr[val]
        pipe = make_pipeline(candidates(cfg["seed"])["hist_gradient_boosting"],
                             list(X.columns), cfg).fit(X.iloc[fit], y.iloc[fit])
        t = best_threshold(y.iloc[val], pipe.predict_proba(X.iloc[val])[:, 1])
        prob[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        pred[te] = prob[te] >= t
        m = evaluate(y.iloc[te], prob[te], t)
        rows.append({"fold": k, **{n: m[n] for n in
                     ("pr_auc", "roc_auc", "recall", "precision", "brier")}})
        if k == 0:
            sample = X.iloc[te].sample(min(cfg["shap_sample"], len(te)), random_state=cfg["seed"])
            ex = explainer_for(pipe, X.iloc[fit].head(200))
            names = pipe.named_steps["preprocess"].get_feature_names_out()
            shap_mean = pd.Series(np.abs(shap_matrix(pipe, ex, sample)).mean(0), index=names)
    return prob, pred, pd.DataFrame(rows), shap_mean.sort_values(ascending=False)

def fairness_intervals(y, pred, audit, groups, cfg):
    """Bootstrap whole patients, so repeat visits stay together."""
    y, pred = np.asarray(y), np.asarray(pred)
    pid = pd.factorize(groups)[0]
    n_pat = pid.max() + 1
    rng = np.random.default_rng(cfg["seed"])
    members = [(a, g, audit[a].to_numpy() == g) for a in audit for g in sorted(audit[a].unique())]
    parts = {"recall": (y & pred, y), "fpr": ((1 - y) & pred, 1 - y), "precision": (y & pred, pred)}
    num = np.stack([[np.where(m, parts[k][0], 0) for k in METRICS] for *_, m in members])
    den = np.stack([[np.where(m, parts[k][1], 0) for k in METRICS] for *_, m in members])
    num, den = num.reshape(-1, len(y)), den.reshape(-1, len(y))
    def ratios(w):
        d = den @ w
        return np.divide(num @ w, d, out=np.full(len(d), np.nan), where=d > 0).reshape(len(members), -1)
    point = ratios(np.ones(len(y)))
    draws = np.stack([ratios(np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)[pid]
                             .astype(float)) for _ in range(cfg["bootstrap_samples"])])
    rows = []
    for i, (a, g, m) in enumerate(members):
        row = {"attribute": a, "group": g, "n": int(m.sum()), "positives": int(y[m].sum())}
        for j, k in enumerate(METRICS):
            v = draws[:, i, j][~np.isnan(draws[:, i, j])]
            lo, hi = np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)
            row.update({k: point[i, j], f"{k}_low": lo, f"{k}_high": hi})
        rows.append(row)
    gaps = []
    for a in audit:
        # only groups with enough readmissions, and not the "Missing" label
        keep = [i for i, (att, g, m) in enumerate(members) if att == a
                and y[m].sum() >= cfg["min_group_positives"] and g != "Missing"]
        if len(keep) < 2:
            continue
        for j, k in enumerate(METRICS):
            d = np.nanmax(draws[:, keep, j], 1) - np.nanmin(draws[:, keep, j], 1)
            gaps.append({"attribute": a, "metric": k, "groups_compared": len(keep),
                         "gap": np.ptp(point[keep, j]),
                         "low": np.quantile(d, 0.025), "high": np.quantile(d, 0.975)})
    return pd.DataFrame(rows), pd.DataFrame(gaps)

def calibration(y, prob, audit, cfg, fig_path):
    """Predicted against observed risk for each large enough group."""
    y = np.asarray(y)
    fig, axes = plt.subplots(1, len(audit.columns), figsize=(6 * len(audit.columns), 5.5))
    rows = []
    for ax, attr in zip(np.atleast_1d(axes), audit.columns):
        top = 0.0
        for g in sorted(audit[attr].unique()):
            m = audit[attr].to_numpy() == g
            if y[m].sum() < cfg["min_group_positives"]:
                continue
            obs, exp = calibration_curve(y[m], prob[m], n_bins=8, strategy="quantile")
            # equal-count bins, so a plain mean is the expected calibration error
            rows.append({"attribute": attr, "group": g, "mean_predicted": prob[m].mean(),
                         "observed_rate": y[m].mean(), "ece": np.abs(obs - exp).mean()})
            ax.plot(exp, obs, marker="o", label=g)
            top = max(top, obs.max(), exp.max())
        ax.plot([0, top], [0, top], "k:", label="perfect")
        ax.set(title=attr, xlabel="predicted risk", ylabel="observed rate")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=130)
    plt.close(fig)
    return pd.DataFrame(rows)

def run(cfg, root=ROOT):
    rep = root / cfg["report_dir"] / "robustness"
    rep.mkdir(parents=True, exist_ok=True)
    df = load_raw(root / cfg["raw_path"])
    validate(df, cfg)
    X, y, groups, audit = build(df, cfg)
    folds, fair, gaps, cal, shaps = [], [], [], [], []
    for name, drop in SETTINGS.items():
        Xs = X.drop(columns=drop, errors="ignore")
        prob, pred, f, s = cross_validate(Xs, y, groups, cfg)
        g, gp = fairness_intervals(y, pred, audit, groups, cfg)
        c = calibration(y, prob, audit, cfg, rep / f"calibration_{name}.png")
        for table, store in ((f, folds), (g, fair), (gp, gaps), (c, cal)):
            store.append(table.assign(setting=name))
        shaps.append(s.head(10).rename_axis("feature").reset_index(name="mean_abs_shap")
                     .assign(setting=name))
        print(name, f[["pr_auc", "roc_auc", "recall", "precision"]].mean().round(4).to_dict())
    for store, file in ((folds, "cv_folds"), (fair, "fairness_intervals"), (gaps, "fairness_gaps"),
                        (cal, "calibration_by_group"), (shaps, "shap_top")):
        pd.concat(store, ignore_index=True).to_csv(rep / f"{file}.csv", index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    run(load_config(ap.parse_args().config))
