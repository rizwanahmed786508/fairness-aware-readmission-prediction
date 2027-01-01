# Fairness-Aware and Explainable Hospital Readmission Prediction

Predicts whether a diabetes patient will return to hospital within **30 days** of discharge, checks how errors differ across groups, and explains the model.

> For education and research only. Not clinically validated. Not medical advice.

## Features
- Data quality checks and missing-value report
- Patient-grouped train, validation and test split (no patient in two parts)
- Comparison of four models
- Fairness audit by race, gender and age (Fairlearn)
- Bias mitigation experiment (Equalized Odds)
- Explanations with SHAP
- 5-fold cross-validation, feature ablation, bootstrap intervals and calibration by group
- FastAPI service, Streamlit dashboard, automated tests

## Results (test set, 19,802 encounters)

| Model | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|
| Dummy (baseline) | 0.112 | 0.500 | 1.000 | 0.112 |
| Logistic Regression | 0.219 | 0.665 | 0.447 | 0.199 |
| Random Forest | 0.220 | 0.671 | 0.402 | 0.214 |
| **Gradient Boosting** (selected) | **0.229** | **0.671** | **0.465** | **0.199** |

The model was chosen on validation data. Performance is **modest**: about 4 of every 5 warnings are false alarms.

**Fairness (this split):** recall is similar for African American (0.475) and Caucasian (0.466) patients, and higher for women (0.492) than men (0.433). See the cross-validated results below for more reliable group comparisons.

![Precision-recall curve](reports/figures/pr_curve.png)
![SHAP summary](reports/figures/shap_beeswarm.png)

## Robustness (5-fold patient-grouped cross-validation, gradient boosting)

| Features | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|
| All | 0.228 ± 0.005 | 0.672 | 0.408 | 0.218 |
| No payer code | 0.225 ± 0.004 | 0.670 | 0.393 | 0.218 |
| No payer code, no discharge disposition | 0.204 ± 0.004 | 0.643 | 0.435 | 0.189 |

The model depends on discharge disposition, but much less on payer code. The clearest fairness gap is by **age**: recall is 0.63 for ages 20-30 and 0.32 for ages 90-100.

![Calibration by group](reports/robustness/calibration_all_features.png)

## How to run
Needs Python 3.13 (the version used for testing).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data.download      # or copy diabetic_data.csv into data/raw/
python -m src.models.train       # took about 5 minutes on 2 CPU cores
python -m src.models.robustness  # cross-validation and ablation, about 3 minutes
pytest                           # tests use synthetic data
uvicorn src.api.main:app         # API docs: http://127.0.0.1:8000/docs
python -m streamlit run src/dashboard/app.py
```

Docker files are included (`docker compose up --build`, after training) but have not been tested.

## Project structure
```
configs/   experiment settings
src/       data, features, models, fairness, explainability, api, dashboard
tests/     automated tests
docs/      methodology, model card, data card, final report
reports/   results and figures
```

## Limitations
- US data from 1999-2008. It does not represent Pakistani patients.
- No timestamps, so some fields (discharge type, payer code) may not be known at prediction time.
- Fixed hyperparameters. The four-model comparison and mitigation use one data split.

See [methodology](docs/methodology.md), [model card](docs/model_card.md), [data card](docs/data_card.md) and [final report](docs/final_report.md).

## Dataset
Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008*. UCI Machine Learning Repository. [DOI 10.24432/C5230J](https://doi.org/10.24432/C5230J), CC BY 4.0. Raw data is not included in this repository.

## Author
Rizwan Ahmed, Software Engineering, Sukkur IBA University
