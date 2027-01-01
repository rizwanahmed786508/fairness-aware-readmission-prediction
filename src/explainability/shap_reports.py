"""SHAP on the transformed features, in the model's raw (log-odds) scale."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

def explainer_for(pipe, background):
    pre, model = pipe.named_steps["preprocess"], pipe.named_steps["model"]
    bg = pre.transform(background)
    if hasattr(model, "coef_"):
        return shap.LinearExplainer(model, bg)
    return shap.TreeExplainer(model)

def shap_matrix(pipe, explainer, X):
    values = explainer.shap_values(pipe.named_steps["preprocess"].transform(X))
    values = np.asarray(values)
    return values[..., 1] if values.ndim == 3 else values  # random forest: positive class

def local(pipe, explainer, row, top=8):
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    v = shap_matrix(pipe, explainer, row)[0]
    order = np.argsort(-np.abs(v))[:top]
    return [{"feature": str(names[i]), "contribution": float(v[i])} for i in order]

def global_report(pipe, explainer, X, fig_dir, csv_path):
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    values = shap_matrix(pipe, explainer, X)
    table = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(0)})
    table.sort_values("mean_abs_shap", ascending=False).to_csv(csv_path, index=False)
    data = pipe.named_steps["preprocess"].transform(X)
    for kind, name in (("dot", "shap_beeswarm"), ("bar", "shap_bar")):
        shap.summary_plot(values, data, feature_names=names, plot_type=kind, show=False)
        plt.tight_layout()
        plt.savefig(fig_dir / f"{name}.png", dpi=150)
        plt.close("all")
