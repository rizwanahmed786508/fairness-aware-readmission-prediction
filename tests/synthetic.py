"""FAKE data with the same column names, only for testing the code."""
import numpy as np
import pandas as pd

def make(n=3000, seed=0):
    r = np.random.default_rng(seed)
    ch = lambda v, p=None: r.choice(v, n, p=p)
    inpatient = r.poisson(0.6, n)
    p = 1 / (1 + np.exp(-(-2.4 + 0.6 * inpatient)))
    y = np.where(r.random(n) < p, "<30", ch([">30", "NO"]))
    df = pd.DataFrame({
        "encounter_id": np.arange(n), "patient_nbr": r.integers(0, int(n * 0.7), n),
        "race": ch(["Caucasian", "AfricanAmerican", "Asian", "?"], [0.65, 0.28, 0.04, 0.03]),
        "gender": ch(["Female", "Male"]), "age": ch(["[40-50)", "[60-70)", "[70-80)"]),
        "weight": "?", "payer_code": ch(["MC", "HM", "?"]), "discharge_disposition_id": ch([1, 3, 6, 11], [0.6, 0.2, 0.15, 0.05]),
        "time_in_hospital": r.integers(1, 15, n), "num_lab_procedures": r.integers(1, 100, n),
        "num_procedures": r.integers(0, 7, n), "num_medications": r.integers(1, 40, n),
        "number_outpatient": r.poisson(0.3, n), "number_emergency": r.poisson(0.2, n),
        "number_inpatient": inpatient, "number_diagnoses": r.integers(1, 10, n),
        "diag_1": ch(["250.83", "428", "V57", "486", "?"]), "diag_2": ch(["401", "250", "E885"]),
        "diag_3": ch(["599", "715", "?"]), "A1Cresult": ch(["None", ">8", "Norm"]),
        "max_glu_serum": ch(["None", ">200"]), "insulin": ch(["No", "Up", "Steady"]),
        "diabetesMed": ch(["Yes", "No"]), "readmitted": y,
    })
    return df
