"""TF-IDF + Logistic Regression / Linear SVM, compared with cross-validation."""
from pathlib import Path

import joblib
import mlflow
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.common import SEED, get_args, get_metrics, load_data, log_report, setup_mlflow


def build_models():
    # class_weight="balanced" makes mistakes on rare classes cost more.
    return {
        "logreg": LogisticRegression(class_weight="balanced", max_iter=2000),
        # LinearSVC gives no probabilities, so we calibrate it to get them.
        "linear_svm": CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3),
    }


def main():
    args = get_args()
    setup_mlflow(args.sample)
    data = load_data(args.sample)
    x_train, y_train = data["train"]
    x_val, y_val = data["validation"]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    out = Path("models")
    out.mkdir(exist_ok=True)

    for name, classifier in build_models().items():
        # TF-IDF is inside the pipeline, so each fold learns its vocabulary
        # only from its own training part. This prevents data leakage.
        model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
                          ("clf", classifier)])
        with mlflow.start_run(run_name=name):
            scores = cross_val_score(model, x_train, y_train, cv=folds,
                                     scoring="f1_macro")
            model.fit(x_train, y_train)
            predictions = model.predict(x_val)
            path = out / f"{name}.joblib"
            joblib.dump(model, path)

            mlflow.log_params({"model": name, "ngram_range": "1,2",
                               "class_weight": "balanced", "seed": SEED})
            mlflow.log_metrics({"cv_macro_f1_mean": scores.mean(),
                                "cv_macro_f1_std": scores.std(),
                                **get_metrics(y_val, predictions, "val")})
            log_report(y_val, predictions, "val")
            mlflow.log_artifact(str(path), "model")
            print(f"{name}: CV macro-F1 {scores.mean():.3f} +/- {scores.std():.3f}")


if __name__ == "__main__":
    main()
