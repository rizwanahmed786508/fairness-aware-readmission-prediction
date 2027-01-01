"""Fairlearn ExponentiatedGradient with an Equalized Odds constraint."""
import numpy as np
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
from sklearn.linear_model import LogisticRegression

def mitigate(pre, X_train, y_train, s_train, X_test, seed):
    """Train a balanced baseline and a constrained model on the same data."""
    A, B = pre.fit_transform(X_train), pre.transform(X_test)
    base = LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced").fit(A, y_train)
    eg = ExponentiatedGradient(
        LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced"),
        constraints=EqualizedOdds(), eps=0.02, max_iter=20)
    eg.fit(A, y_train, sensitive_features=s_train)
    pred = np.asarray(eg.predict(B, random_state=seed)).astype(int)
    # expected probability of a positive decision (the predictor is randomised)
    score = eg._pmf_predict(B)[:, 1]
    return base.predict(B), base.predict_proba(B)[:, 1], pred, score
