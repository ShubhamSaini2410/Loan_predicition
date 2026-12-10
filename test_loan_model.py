"""Smoke checks for the dataset, model pipeline, and Streamlit submit flow."""
import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest
from loan_model import FEATURES, split_dataset, train_and_evaluate


class LoanDemoTests(unittest.TestCase):
    def test_profiles_are_disjoint(self):
        train, test, _, _ = split_dataset()
        self.assertTrue(train.merge(test, on=FEATURES).empty)

    def test_scores_and_unknown_category(self):
        model, report = train_and_evaluate()
        row = pd.DataFrame([[50000, 10000, 5, 640, "UNSEEN", "No"]], columns=FEATURES)
        self.assertIn(int(model.predict(row)[0]), (0, 1))
        self.assertGreater(report["metrics"]["logistic_regression"]["roc_auc"],
                           report["metrics"]["baseline"]["roc_auc"])

    def test_user_can_submit_example(self):
        app = AppTest.from_file("app.py").run(timeout=30)
        self.assertFalse(app.exception)
        app.button[0].click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertRegex(app.success[0].value, r"Predicted dataset label: [01]")


if __name__ == "__main__":
    unittest.main()
