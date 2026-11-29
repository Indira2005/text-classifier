"""Find the model's mistakes and use SHAP to see which words drove them."""
from pathlib import Path

import mlflow
import pandas as pd
import shap

from src.common import LABELS, get_args, load_data, setup_mlflow
from src.predictor import Predictor


def main():
    args = get_args()
    setup_mlflow(args.sample)
    predictor = Predictor()
    # Analyse validation data. The test set stays untouched for the final score.
    texts, labels = load_data(args.sample)["validation"]
    probabilities = predictor.predict_proba(texts)

    table = pd.DataFrame({
        "text": texts,
        "true": [LABELS[i] for i in labels],
        "predicted": [LABELS[i] for i in probabilities.argmax(axis=1)],
        "confidence": probabilities.max(axis=1),
    })
    errors = table[table["true"] != table["predicted"]].sort_values(
        "confidence", ascending=False)
    out = Path("reports")
    out.mkdir(exist_ok=True)
    errors.to_csv(out / "errors.csv", index=False)
    print(f"{len(errors)} mistakes out of {len(table)}")
    if len(errors):
        print(errors.groupby(["true", "predicted"]).size()
              .sort_values(ascending=False).head(5))

    # Explain the most confident mistakes. With no mistakes, explain 3 examples.
    chosen = (errors if len(errors) else table).head(5)["text"].tolist()
    explainer = shap.Explainer(predictor.predict_proba,
                               shap.maskers.Text(r"\W+"), output_names=LABELS)
    values = explainer(chosen, max_evals=200)
    html = shap.plots.text(values, display=False)
    (out / "shap.html").write_text(f"<meta charset='utf-8'>{html}", encoding="utf-8")

    with mlflow.start_run(run_name="error_analysis"):
        mlflow.log_artifacts(str(out), "error_analysis")
    print("Saved reports/errors.csv and reports/shap.html")


if __name__ == "__main__":
    main()
