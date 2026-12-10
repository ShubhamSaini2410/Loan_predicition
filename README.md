# Loan Status Classification Demo

An educational ML portfolio project: train a classifier on a tabular CSV, compare it against a majority-class baseline, and try a fictional example in Streamlit. The app predicts numeric **dataset labels**. It does not decide whether someone qualifies for a loan.

## Quick start

Tested model evaluation on Python 3.12. From the repository root, with an activated virtual environment:

```bash
python -m pip install -r requirements.txt
python evaluate.py
python -m streamlit run app.py
```

Open the local URL Streamlit prints, then click **Predict dataset label** with the default fictional values. Expand **See held-out evaluation** for the baseline comparison. To run the data, model, and form smoke tests:

```bash
python -m unittest -v
```

## How it works

- `loan_data.csv` is the 45,000-row CSV already in this repository. The model uses income, requested amount, credit-history length, credit score, loan intent, and previous default status. It trains on `loan_status` as coded (0/1); the code does not assume which code means approved.
- `loan_model.py` keeps duplicate model input profiles together when splitting the data. It fits scaling and categorical encoding on the training partition only and can handle unseen categories at inference.
- `evaluate.py` prints holdout metrics and confusion matrices. `app.py` reuses the same pipeline and caches the trained pipeline across reruns. Neither loads a pickled model.
- The model omits demographic fields and interest rate: the latter could be assigned after a lending decision in a real workflow. Dropping these fields does not remove proxy bias.

## Reference run

Seed 42, 36,000 training rows and 9,000 held-out rows. Label 1 was 22.3% of the holdout.

| Model | ROC AUC | Average precision (label 1) | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Majority-class baseline | 0.500 | 0.223 | 0.500 |
| Logistic regression | 0.922 | 0.752 | 0.789 |

ROC AUC measures ranking; average precision summarizes precision–recall for label 1; balanced accuracy averages the recall for each label. These are dataset-specific holdout results, not production approval accuracy.

## Limitations

The data provenance, permissions for redistribution beyond the original repository, and exact meaning of the 0/1 codes are unverified. The split is random by model input profile, not temporal or borrower-based. Scores may not generalize; the demo has not been validated for calibration, fairness, or real lending use. Do not enter real applicant information or use this app for credit decisions.
