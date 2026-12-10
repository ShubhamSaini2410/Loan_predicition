"""A reproducible classifier for labels in the portfolio dataset only."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().with_name("loan_data.csv")
TARGET = "loan_status"
NUMERIC = ["person_income", "loan_amnt", "cb_person_cred_hist_length", "credit_score"]
CATEGORICAL = ["loan_intent", "previous_loan_defaults_on_file"]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42


def split_dataset(path=DATA):
    df = pd.read_csv(path, usecols=FEATURES + [TARGET]).drop_duplicates()
    if df.empty or df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("The demo requires a non-empty dataset with no missing feature or label values.")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Expected both dataset labels, 0 and 1.")
    # Different rows for the same reduced feature profile should not cross the split.
    profiles = df[FEATURES].drop_duplicates()
    train_profiles, test_profiles = train_test_split(profiles, test_size=0.2, random_state=SEED)
    train = df.merge(train_profiles, on=FEATURES, validate="many_to_one")
    test = df.merge(test_profiles, on=FEATURES, validate="many_to_one")
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def build_model():
    return Pipeline([
        ("preprocess", ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def train_and_evaluate(path=DATA):
    x_train, x_test, y_train, y_test = split_dataset(path)
    baseline = DummyClassifier(strategy="prior").fit(x_train, y_train)
    model = build_model().fit(x_train, y_train)
    scores = {}
    for name, candidate in (("baseline", baseline), ("logistic_regression", model)):
        p1 = candidate.predict_proba(x_test)[:, list(candidate.classes_).index(1)]
        predicted = candidate.predict(x_test)
        scores[name] = {
            "roc_auc": float(roc_auc_score(y_test, p1)),
            "average_precision": float(average_precision_score(y_test, p1)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        }
    return model, {"train_rows": len(x_train), "test_rows": len(x_test),
                   "test_label_1_rate": float(y_test.mean()), "metrics": scores}
