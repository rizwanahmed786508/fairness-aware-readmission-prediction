---
title: "Fairness-Aware and Explainable Hospital Readmission Prediction"
---

## Abstract
This project predicts whether a diabetes patient is readmitted within 30 days of discharge, and checks how errors differ between groups. The best model was hist_gradient_boosting with a test PR-AUC of 0.229 (a model with no skill gets 0.112). This is a weak to modest result. It is not suitable for clinical use.

## Research question
How do data-quality decisions and fairness-aware evaluation affect predictive performance, subgroup error rates and explainability for 30-day readmission?

## Data
UCI Diabetes 130-US Hospitals, 1999-2008 (DOI 10.24432/C5230J, CC BY 4.0). The file has 101,766 encounters, 50 columns and 71,518 patients. 16,773 patients appear more than once. After removing death and hospice discharges, 99,343 encounters remained. 11.2% of all encounters were readmitted within 30 days.

| column | percent missing |
|---|---|
| weight | 96.860 |
| medical_specialty | 49.080 |
| payer_code | 39.560 |
| race | 2.230 |
| diag_3 | 1.400 |
| diag_2 | 0.350 |
| diag_1 | 0.020 |

Weight was dropped. Missing categories were kept as "Missing".

## Method
Patients were split so that no patient is in two parts: train 63,807, validation 15,734, test 19,802. Race, gender and age were not model inputs. The model and threshold were chosen on validation data only. Details are in methodology.md.

The imputation comparison (median, mean, most frequent) gave identical results. The numeric columns used here have no missing values, so this test tells us nothing about imputation.

## Model results (test set)
| model | PR-AUC | ROC-AUC | recall | precision | Brier |
|---|---|---|---|---|---|
| dummy | 0.112 | 0.500 | 1.000 | 0.112 | 0.099 |
| logistic | 0.219 | 0.665 | 0.447 | 0.199 | 0.095 |
| forest | 0.220 | 0.671 | 0.402 | 0.214 | 0.096 |
| boosting | 0.229 | 0.671 | 0.465 | 0.199 | 0.095 |

The dummy model's recall of 1.0 only means it flags everyone.

At threshold 0.133 the selected model flagged 5,182 encounters. 1,030 of them were true readmissions and 4,152 were false alarms. It missed 1,186 readmissions.

![Precision-recall curve](../reports/figures/pr_curve.png)

![Calibration](../reports/figures/calibration.png)

## Fairness audit
| attribute | group | n | readm. | recall | CI low | CI high | fpr | precision |
|---|---|---|---|---|---|---|---|---|
| race | African American | 3707 | 396 | 0.475 | 0.422 | 0.527 | 0.255 | 0.182 |
| race | Asian | 122 | 10 | 0.400 | 0.100 | 0.700 | 0.170 | 0.174 |
| race | Caucasian | 14886 | 1707 | 0.466 | 0.446 | 0.491 | 0.237 | 0.203 |
| race | Hispanic | 371 | 39 | 0.513 | 0.359 | 0.667 | 0.184 | 0.247 |
| race | Missing | 418 | 38 | 0.237 | 0.105 | 0.368 | 0.158 | 0.130 |
| race | Other | 298 | 26 | 0.500 | 0.308 | 0.674 | 0.165 | 0.224 |
| gender | Female | 10645 | 1188 | 0.492 | 0.468 | 0.520 | 0.248 | 0.200 |
| gender | Male | 9157 | 1028 | 0.433 | 0.407 | 0.465 | 0.222 | 0.198 |
| age | [0-10) | 29 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | - |
| age | [10-20) | 138 | 9 | 0.222 | 0.000 | 0.444 | 0.093 | 0.143 |
| age | [20-30) | 388 | 60 | 0.783 | 0.683 | 0.883 | 0.241 | 0.373 |
| age | [30-40) | 729 | 77 | 0.506 | 0.383 | 0.630 | 0.170 | 0.260 |
| age | [40-50) | 1909 | 202 | 0.396 | 0.327 | 0.458 | 0.187 | 0.200 |
| age | [50-60) | 3469 | 356 | 0.489 | 0.428 | 0.542 | 0.200 | 0.218 |
| age | [60-70) | 4266 | 464 | 0.414 | 0.362 | 0.459 | 0.205 | 0.198 |
| age | [70-80) | 5040 | 587 | 0.484 | 0.445 | 0.526 | 0.265 | 0.194 |
| age | [80-90) | 3287 | 390 | 0.477 | 0.423 | 0.528 | 0.308 | 0.173 |
| age | [90-100) | 547 | 70 | 0.371 | 0.264 | 0.471 | 0.327 | 0.143 |

How to read this:

- Recall for African American and Caucasian patients is very close.
- Recall for women is about 6 points higher than for men.
- The large race gap comes from the "Missing" race group compared with Hispanic patients. Both have few readmissions.
- The large age gap compares ages 10-20 (only 9 readmissions) with ages 20-30. It is too uncertain for a strong conclusion.
- The [0-10) group is too small (29 encounters) and is left out of the gaps.

## Mitigation experiment
Logistic regression with an Equalized Odds constraint was compared with a class-weighted logistic regression.

| attribute | model | recall | precision | specificity | recall_gap | fpr_gap |
|---|---|---|---|---|---|---|
| race | baseline | 0.555 | 0.182 | 0.686 | 0.261 | 0.112 |
| race | mitigated | 0.504 | 0.162 | 0.672 | 0.116 | 0.062 |
| gender | baseline | 0.555 | 0.182 | 0.686 | 0.070 | 0.046 |
| gender | mitigated | 0.589 | 0.161 | 0.614 | 0.040 | 0.034 |
| age | baseline | 0.555 | 0.182 | 0.686 | 0.450 | 0.425 |
| age | mitigated | 0.401 | 0.141 | 0.693 | 0.262 | 0.050 |

The gaps became smaller for all three attributes. The cost differs: for race, recall and precision fell; for gender, recall rose but specificity and precision fell; for age, recall fell a lot. These are results from one split and one seed. The mitigation was applied to logistic regression, not to the selected model. PR-AUC is not compared here because the mitigated predictor is randomised.

## Explainability
| feature | mean_abs_shap |
|---|---|
| num__number_inpatient | 0.297 |
| cat__discharge_disposition_id_1 | 0.173 |
| num__number_diagnoses | 0.051 |
| num__number_emergency | 0.038 |
| cat__diabetesMed_No | 0.034 |
| num__time_in_hospital | 0.030 |
| cat__payer_code_Missing | 0.030 |
| cat__discharge_disposition_id_22 | 0.029 |

![SHAP summary](../reports/figures/shap_beeswarm.png)

The number of previous inpatient visits is the strongest feature. Discharge to home (disposition 1) is second. SHAP shows how the model uses features, not what causes readmission.

## Software
The project has a FastAPI service, a Streamlit dashboard and automated tests. The tests run on synthetic data.

## Limitations
- Old US data. Results do not apply to Pakistani patients.
- The data has no timestamps. Discharge disposition and payer code may not be known, or may reflect hospital processes, at the prediction point.
- payer_code appears among important features. It may act as a proxy for income or access to care.
- Small groups give unstable estimates. Confidence intervals are given for recall only.
- Hyperparameters were fixed, not searched. There was one split and no cross-validation.

## Future work
Cross-validation, a run without payer code and discharge disposition, intervals for all fairness metrics, and mitigation on the boosting model.

## References
1. Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999-2008. UCI Machine Learning Repository.
2. Fairlearn documentation, https://fairlearn.org
3. SHAP documentation, https://shap.readthedocs.io
