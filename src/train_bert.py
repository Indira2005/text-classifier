"""Fine-tune DistilBERT with a plain PyTorch loop and a class-weighted loss."""
import numpy as np
import mlflow
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

from src.common import LABELS, SEED, get_metrics, load_data, log_report, setup_mlflow

MODEL_NAME = "distilbert-base-uncased"
OUT_DIR = "models/distilbert"
EPOCHS, BATCH_SIZE, LR, MAX_LENGTH = 3, 16, 2e-5, 128


def make_loader(texts, labels, tokenizer, shuffle):
    def collate(batch):
        batch_texts, batch_labels = zip(*batch)
        encoded = tokenizer(list(batch_texts), padding=True, truncation=True,
                            max_length=MAX_LENGTH, return_tensors="pt")
        encoded["labels"] = torch.tensor(batch_labels)
        return encoded
    return DataLoader(list(zip(texts, labels)), batch_size=BATCH_SIZE,
                      shuffle=shuffle, collate_fn=collate)


def predict(model, loader, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in loader:
            batch.pop("labels")
            logits = model(**batch.to(device)).logits
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return predictions


def main():
    set_seed(SEED)
    setup_mlflow()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on", device)
    data = load_data()
    x_train, y_train = data["train"]
    x_val, y_val = data["validation"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)}).to(device)

    train_loader = make_loader(x_train, y_train, tokenizer, shuffle=True)
    val_loader = make_loader(x_val, y_val, tokenizer, shuffle=False)

    weights = compute_class_weight("balanced", classes=np.arange(len(LABELS)),
                                   y=np.array(y_train))
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    with mlflow.start_run(run_name="distilbert"):
        mlflow.log_params({"model": MODEL_NAME, "epochs": EPOCHS,
                           "batch_size": BATCH_SIZE, "lr": LR,
                           "max_length": MAX_LENGTH, "seed": SEED})
        best_f1 = -1.0
        for epoch in range(EPOCHS):
            model.train()
            total = 0.0
            for batch in train_loader:
                batch = batch.to(device)
                labels = batch.pop("labels")
                loss = loss_fn(model(**batch).logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total += loss.item()

            predictions = predict(model, val_loader, device)
            score = f1_score(y_val, predictions, average="macro")
            mlflow.log_metrics({"train_loss": total / len(train_loader),
                                "epoch_val_macro_f1": score}, step=epoch)
            print(f"epoch {epoch + 1}: val macro-F1 {score:.3f}")
            if score > best_f1:  # keep only the best epoch
                best_f1, best_predictions = score, predictions
                model.save_pretrained(OUT_DIR)
                tokenizer.save_pretrained(OUT_DIR)

        mlflow.log_metrics(get_metrics(y_val, best_predictions, "val"))
        log_report(y_val, best_predictions, "val")
        mlflow.log_artifacts(OUT_DIR, "model")


if __name__ == "__main__":
    main()
