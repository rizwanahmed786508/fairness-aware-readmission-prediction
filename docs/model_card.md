# Model card
- **Intended use:** learning and research on evaluation and fairness.
- **Prohibited use:** any clinical decision, hospital deployment, or claims about Pakistani patients.
- **Data:** US hospitals, 1999-2008.
- **Evaluation:** see `docs/methodology.md`; results in `reports/metrics.json` and `reports/fairness_by_group.csv`.
- **Measured results:** hist_gradient_boosting, test PR-AUC 0.229, ROC-AUC 0.671, recall 0.465, precision 0.199.
- **Cross-validation:** PR-AUC 0.228 ± 0.005, recall 0.408 ± 0.031. Recall is much lower for ages 90-100 (0.32) than 20-30 (0.63).
- **Caveats:** removing sensitive columns does not guarantee fairness; small groups give unstable estimates.
