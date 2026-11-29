# Emotion Classifier

Classifies short English text into 6 emotions (dataset: `dair-ai/emotion`).

## Run it
Run all commands from this folder. Python 3.12 is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.train_baseline    # 1. TF-IDF baselines
python -m src.train_bert        # 2. DistilBERT (use a GPU)
python -m src.select_model      # 3. pick the best, score it on test data
python -m src.error_analysis    # 4. mistakes + SHAP
mlflow ui --backend-store-uri sqlite:///mlflow.db   # view runs on port 5000
docker compose up --build       # 5. API at http://localhost:8000/docs
python -m pytest -q             # tests (needs step 3 done)
```

**No GPU?** Run steps 1-2 in Google Colab with a GPU runtime. Keep all later
steps on the same machine as training, because MLflow stores file locations.
So run steps 3-4 in Colab too, then download `models/best` into this folder
for Docker. Use matching library versions in both places
(`pip freeze` shows them), or the saved model may not load.

**GPU on your laptop?** Install the CUDA build of PyTorch using the selector on
pytorch.org. If you run out of memory, lower `BATCH_SIZE` to 8.

## Quick check without the real data
Add `--sample` to steps 1, 3 and 4 and skip step 2. The data is fake, so the
scores mean nothing. Do not quote them.

## Design choices
- **Macro-F1** gives every class equal weight, so rare classes count.
- **Class weights** handle imbalance without copying or dropping data. 
- **Cross-validation** is used for the baselines. DistilBERT uses the fixed
  validation set, because training it 5 times is expensive.
- Models are chosen on **validation** data. Only the winner is scored on **test**.
- **Celery + Redis** lets large batches run without blocking the request.

## Results 
| Model | CV macro-F1 | Validation macro-F1 | Test macro-F1 |
|---|---|---|---|
| Logistic Regression | 0.818 | 0.85 | not tested |
| Linear SVM | 0.849 | 0.87 | not tested |
| DistilBERT | n/a | 0.91 | 0.89 |

## Error analysis
- 126 of 2,000 validation texts were misclassified.
- The most common mistake was joy predicted as love (36 cases).
- In 10 high-confidence cases of this mistake, some labels looked debatable.Fill in after training on the real data.

