"""One way to load and use either kind of model."""
import json
from pathlib import Path

import joblib
import numpy as np

from src.common import LABELS


class Predictor:
    def __init__(self, folder="models/best"):
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        self.name, self.kind = meta["name"], meta["kind"]
        if self.kind == "sklearn":
            self.model = joblib.load(folder / f"{self.name}.joblib")
        else:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(folder)
            self.model = AutoModelForSequenceClassification.from_pretrained(folder).eval()

    def predict_proba(self, texts, batch_size=32):
        """One row per text, one probability per label."""
        texts = [str(t) for t in texts]
        if self.kind == "sklearn":
            return self.model.predict_proba(texts)
        rows = []
        for start in range(0, len(texts), batch_size):
            encoded = self.tokenizer(texts[start:start + batch_size], padding=True,
                                     truncation=True, max_length=128,
                                     return_tensors="pt")
            with self.torch.no_grad():
                logits = self.model(**encoded).logits
            rows.append(self.torch.softmax(logits, dim=1).numpy())
        return np.vstack(rows)

    def predict_ids(self, texts):
        return self.predict_proba(texts).argmax(axis=1).tolist()

    def predict(self, texts):
        return [{"label": LABELS[int(row.argmax())], "confidence": float(row.max())}
                for row in self.predict_proba(texts)]
