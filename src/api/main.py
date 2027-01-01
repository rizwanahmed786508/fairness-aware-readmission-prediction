"""Local research API. Not a medical device."""
import json, os
from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from src.config import ROOT
from src.explainability.shap_reports import explainer_for, local

DISCLAIMER = ("For educational and research purposes only. Not clinically validated, not a "
              "medical device, and must not be used for decisions about patient care.")
app = FastAPI(title="Readmission Research API", description=DISCLAIMER)

def base() -> Path:
    return Path(os.getenv("PROJECT_ROOT", ROOT))

@lru_cache
def bundle_at(path):
    b = joblib.load(path)
    b["explainer"] = explainer_for(b["pipeline"], b["background"])
    return b

def bundle():
    path = base() / "artifacts/model.joblib"
    if not path.exists():
        raise HTTPException(503, "Model not trained yet. Run: python -m src.models.train")
    return bundle_at(str(path))

class Record(BaseModel):
    """Encounter fields. Identifiers and sensitive attributes are rejected."""
    model_config = ConfigDict(extra="forbid")
    time_in_hospital: int = Field(ge=1, le=14)
    num_lab_procedures: int = Field(ge=0, le=200)
    num_procedures: int = Field(ge=0, le=20)
    num_medications: int = Field(ge=0, le=100)
    number_outpatient: int = Field(ge=0, le=100)
    number_emergency: int = Field(ge=0, le=100)
    number_inpatient: int = Field(ge=0, le=100)
    number_diagnoses: int = Field(ge=1, le=20)
    categorical: dict[str, str] = Field(
        default_factory=dict, description="Other model columns; omitted ones become 'Missing'.")

def frame(record, meta):
    data = record.model_dump()
    cats = data.pop("categorical")
    unknown = set(cats) - (set(meta["columns"]) - set(meta["numeric_columns"]))
    if unknown:
        raise HTTPException(422, f"Unknown or not allowed fields: {sorted(unknown)}")
    return pd.DataFrame([{c: data[c] if c in meta["numeric_columns"] else cats.get(c, "Missing")
                          for c in meta["columns"]}])

def stamp(meta):
    return {"model": meta["model"], "version": meta["trained_at"],
            "target": meta["target"], "disclaimer": DISCLAIMER}

def report(name):
    path = base() / "reports" / name
    if not path.exists():
        raise HTTPException(503, f"{name} not generated yet")
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return json.loads(pd.read_csv(path).to_json(orient="records"))

@app.get("/health")
def health():
    return {"status": "ok", "model_ready": (base() / "artifacts/model.joblib").exists()}

@app.get("/model-info")
def model_info(b=Depends(bundle)):
    return {**stamp(b["meta"]), "threshold": b["meta"]["threshold"], "columns": b["meta"]["columns"]}

@app.post("/predict")
def predict(record: Record, b=Depends(bundle)):
    p = float(b["pipeline"].predict_proba(frame(record, b["meta"]))[0, 1])
    return {**stamp(b["meta"]), "score": p, "flagged": p >= b["meta"]["threshold"]}

@app.post("/explanations/local")
def explain(record: Record, b=Depends(bundle)):
    return {**stamp(b["meta"]), "scale": "model raw output (not causal)",
            "contributions": local(b["pipeline"], b["explainer"], frame(record, b["meta"]))}

@app.get("/explanations/global")
def explain_global():
    return report("shap_global.csv")[:25]

@app.get("/evaluation/overall")
def overall():
    return report("metrics.json")

@app.get("/evaluation/fairness")
def fairness():
    return {"by_group": report("fairness_by_group.csv"), "gaps": report("fairness_gaps.csv")}
