"""Model wrappers: the fine-tuned classifier and the zero-shot baseline.

torch / transformers are imported lazily inside the constructors so the rest of the
API (and the test suite / CI) imports without them.

Both wrappers expose  predict(text) -> {label, class_name, confidence, probabilities}.
"""
from __future__ import annotations

from typing import Dict, List, Sequence


def _result(class_names: Sequence[str], probs: Sequence[float]) -> dict:
    best = max(range(len(probs)), key=lambda i: probs[i])
    return {
        "label": best,
        "class_name": class_names[best],
        "confidence": float(probs[best]),
        "probabilities": {n: float(p) for n, p in zip(class_names, probs)},
    }


class FineTunedPredictor:
    """AutoModelForSequenceClassification loaded from a checkpoint directory."""

    def __init__(self, model_dir: str, class_names: Sequence[str], max_len: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.class_names = list(class_names)
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        # checkpoints are shipped in fp16 to fit the free storage limit; run in fp32 on CPU
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, torch_dtype=torch.float32
        ).eval()

    def predict(self, text: str) -> dict:
        torch = self._torch
        enc = self.tokenizer(text, truncation=True, max_length=self.max_len, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**enc).logits[0]
        return _result(self.class_names, torch.softmax(logits, dim=-1).tolist())


class ZeroShotPredictor:
    """Zero-shot baseline: NO training on the task.

    The untuned base model embeds the input and one natural-language description per
    label (mean-pooled, L2-normalised); the prediction is the closest description by
    cosine similarity, softmaxed at a fixed temperature (confidence is NOT calibrated).
    """

    def __init__(self, model_name: str, class_names: Sequence[str], descriptions: Dict[str, str],
                 max_len: int = 128, temperature: float = 0.05):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.class_names = list(class_names)
        self.max_len = max_len
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.label_emb = self._embed([descriptions[n] for n in self.class_names])

    def _embed(self, texts: List[str]):
        torch = self._torch
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_len,
                             padding=True, return_tensors="pt")
        with torch.no_grad():
            hidden = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, dim=-1)

    def predict(self, text: str) -> dict:
        torch = self._torch
        emb = self._embed([text])
        sims = (emb @ self.label_emb.T)[0]
        return _result(self.class_names, torch.softmax(sims / self.temperature, dim=-1).tolist())

    def predict_many(self, texts: List[str], batch_size: int = 32) -> List[int]:
        torch = self._torch
        preds: List[int] = []
        for i in range(0, len(texts), batch_size):
            sims = self._embed(texts[i : i + batch_size]) @ self.label_emb.T
            preds.extend(sims.argmax(dim=-1).tolist())
        return preds
