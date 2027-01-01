import json
import joblib
import pandas as pd
import streamlit as st
from src.api.main import DISCLAIMER, base
from src.explainability.shap_reports import explainer_for, local

rep = base() / "reports"
st.set_page_config(page_title="Readmission Fairness Audit", layout="wide")
st.warning(DISCLAIMER)
if not (rep / "metrics.json").exists():
    st.error("No results yet. Run: python -m src.models.train")
    st.stop()
m = json.loads((rep / "metrics.json").read_text())
csv = lambda n: pd.read_csv(rep / n)
img = lambda n: st.image(str(rep / "figures" / n))
page = st.sidebar.radio("Page", ["Overview", "Data quality", "Model performance",
                                 "Fairness audit", "Explainability", "Prediction demo", "Methodology"])
st.title(page)
st.caption("Positive class: readmitted within 30 days. Data: UCI Diabetes 130-US Hospitals (CC BY 4.0).")

if page == "Overview":
    st.write("Research prototype studying data quality, subgroup errors and explanations.")
    st.json(m["data"])
elif page == "Data quality":
    st.dataframe(csv("missingness.csv"))
    st.dataframe(csv("subgroup_prevalence.csv"))
elif page == "Model performance":
    st.write(f"Selected on validation PR-AUC: **{m['selected_model']}**. Table below is the test set.")
    st.dataframe(pd.DataFrame(m["test"]).T.drop(columns="confusion"))
    st.json(m["test"][m["selected_model"]]["confusion"])
    for f in ("pr_curve.png", "roc_curve.png", "calibration.png"):
        img(f)
elif page == "Fairness audit":
    g = csv("fairness_by_group.csv")
    st.dataframe(g)
    attr = st.selectbox("Attribute", g["attribute"].unique())
    st.bar_chart(g[g.attribute == attr].set_index("group")[["recall", "fpr", "precision"]], stack=False)
    st.subheader("Gaps (large-enough groups only)")
    st.dataframe(csv("fairness_gaps.csv"))
    st.subheader("Mitigation experiment")
    st.dataframe(csv("mitigation.csv"))
elif page == "Explainability":
    st.write("SHAP describes how the model uses features. It does not show causes.")
    img("shap_beeswarm.png")
    img("shap_bar.png")
elif page == "Prediction demo":
    b = joblib.load(base() / "artifacts/model.joblib")
    row = dict(b["example"])
    st.write("Change the values of an example encounter.")
    for c in b["meta"]["numeric_columns"]:
        row[c] = st.number_input(c, min_value=0, value=int(row[c]))
    X = pd.DataFrame([row])[b["meta"]["columns"]]
    st.metric("Model score", f"{b['pipeline'].predict_proba(X)[0, 1]:.3f}")
    st.dataframe(pd.DataFrame(local(b["pipeline"], explainer_for(b["pipeline"], b["background"]), X)))
else:
    st.markdown((base() / "docs/methodology.md").read_text())
