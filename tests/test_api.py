import pytest
from fastapi.testclient import TestClient
from src.api.main import app

BODY = dict(time_in_hospital=3, num_lab_procedures=40, num_procedures=1, num_medications=12,
            number_outpatient=0, number_emergency=0, number_inpatient=1, number_diagnoses=6,
            categorical={"insulin": "Up"})

@pytest.fixture
def client(project, monkeypatch):
    monkeypatch.setenv("PROJECT_ROOT", str(project))
    return TestClient(app)

def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_ready": True}

def test_predict_and_explain(client):
    r = client.post("/predict", json=BODY).json()
    assert 0 <= r["score"] <= 1 and "disclaimer" in r
    assert client.post("/explanations/local", json=BODY).json()["contributions"]

@pytest.mark.parametrize("bad", [{"time_in_hospital": 99}, {"patient_name": "x"},
                                 {"categorical": {"race": "Asian"}}])
def test_invalid_input(client, bad):
    assert client.post("/predict", json=BODY | bad).status_code == 422

def test_reports(client):
    for url in ["/model-info", "/evaluation/overall", "/evaluation/fairness", "/explanations/global"]:
        assert client.get(url).status_code == 200

def test_dashboard_pages(project, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.config import ROOT
    monkeypatch.setenv("PROJECT_ROOT", str(project))
    at = AppTest.from_file(str(ROOT / "src/dashboard/app.py"), default_timeout=120).run()
    assert not at.exception
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
