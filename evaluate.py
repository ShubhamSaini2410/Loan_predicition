"""Run: python evaluate.py."""
import json
from loan_model import train_and_evaluate

if __name__ == "__main__":
    _, report = train_and_evaluate()
    print(json.dumps(report, indent=2))
