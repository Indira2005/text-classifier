"""Pick the run with the best validation macro-F1, then test that one model."""
import json
import shutil
from pathlib import Path

import mlflow

from src.common import get_args, get_metrics, load_data, log_report, setup_mlflow
from src.predictor import Predictor

BEST = Path("models/best")


def main():
    args = get_args()
    experiment = setup_mlflow(args.sample)
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.val_macro_f1 DESC"])
    runs = runs[runs["tags.mlflow.runName"] != "final_test"]
    if runs.empty:
        raise SystemExit("No finished runs found. Train a model first.")
    best = runs.iloc[0]
    name = best["tags.mlflow.runName"]

    if BEST.exists():
        shutil.rmtree(BEST)
    # Download from the winning run, so we get exactly the model that was scored.
    downloaded = Path(mlflow.artifacts.download_artifacts(
        run_id=best["run_id"], artifact_path="model"))
    shutil.copytree(downloaded, BEST)
    kind = "bert" if name == "distilbert" else "sklearn"
    meta = {"name": name, "kind": kind, "run_id": best["run_id"]}
    (BEST / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Best: {name} (val macro-F1 {best['metrics.val_macro_f1']:.3f})")

    x_test, y_test = load_data(args.sample)["test"]
    predictions = Predictor(BEST).predict_ids(x_test)
    with mlflow.start_run(run_name="final_test"):
        mlflow.log_param("selected_run_id", best["run_id"])
        mlflow.log_metrics(get_metrics(y_test, predictions, "test"))
        log_report(y_test, predictions, "test")


if __name__ == "__main__":
    main()
