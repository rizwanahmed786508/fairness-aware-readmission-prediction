from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def preprocessor(columns, numeric_cfg, impute="median"):
    numeric = [c for c in columns if c in numeric_cfg]
    categorical = [c for c in columns if c not in numeric_cfg]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy=impute)),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                              sparse_output=False), categorical),
    ], sparse_threshold=0)

def candidates(seed):
    return {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=3000, C=0.1),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=50, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=200, max_leaf_nodes=15,
            min_samples_leaf=100, random_state=seed),
    }

def make_pipeline(estimator, columns, cfg, impute="median"):
    return Pipeline([("preprocess", preprocessor(columns, cfg["numeric_columns"], impute)),
                     ("model", estimator)])
