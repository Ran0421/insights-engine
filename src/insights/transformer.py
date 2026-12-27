"""Transfer learning: fine-tune a pretrained encoder (DistilBERT by default) for multi-label
emotion detection, plus an inference wrapper with length-sorted batching and optional
int8 dynamic quantisation for CPU serving.

NOTE: torch/transformers are imported lazily so the rest of the package (SQL layer, API,
baseline) works without the deep-learning dependencies installed.
Install them with: pip install -r requirements-dl.txt
"""
from pathlib import Path

import numpy as np

from .base import EmotionModel, read_meta, save_meta
from .config import BASE_MODEL, MAX_LEN


def train_transformer(train_texts, Y_train, val_texts, Y_val, labels, out_dir,
                      base_model=BASE_MODEL, epochs=3, lr=5e-5, batch_size=32,
                      max_len=MAX_LEN, use_pos_weight=True, seed=42):
    """Fine-tunes `base_model` with BCE-with-logits (one independent sigmoid per label).
    pos_weight up-weights rare emotions. Saves the best epoch (by micro-F1 @0.5) to out_dir."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
        Trainer, TrainingArguments, set_seed,
    )

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(labels),
        problem_type="multi_label_classification",
        id2label={i: l for i, l in enumerate(labels)},
        label2id={l: i for i, l in enumerate(labels)},
    )

    class DS(torch.utils.data.Dataset):
        def __init__(self, texts, Y):
            self.enc = tok(list(texts), truncation=True, max_length=max_len)
            self.Y = np.asarray(Y, dtype=np.float32)

        def __len__(self):
            return len(self.Y)

        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            item["labels"] = self.Y[i]  # numpy row; stacked into a float tensor by collate() below
            return item

    pos_weight = None
    if use_pos_weight:
        pos = np.asarray(Y_train).sum(0)
        neg = len(Y_train) - pos
        pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, 20.0), dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels_ = inputs.pop("labels")
            outputs = model(**inputs)
            w = pos_weight.to(outputs.logits.device) if pos_weight is not None else None
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs.logits, labels_, pos_weight=w)
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        from sklearn.metrics import f1_score
        logits, y = eval_pred
        pred = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)
        return {
            "f1_micro": f1_score(y, pred, average="micro", zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        }

    # Explicit warmup step count (6% of training). `warmup_ratio` was removed in transformers 5.x and
    # `warmup_steps` only accepts a ratio in 5.x, so computing whole steps works on old and new versions.
    steps_per_epoch = -(-len(Y_train) // batch_size)  # ceil division
    warmup_steps = max(1, int(0.06 * steps_per_epoch * epochs))

    args = TrainingArguments(
        output_dir=str(Path(out_dir) / "_checkpoints"),
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_micro",
        save_total_limit=1,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        fp16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,  # plain torch Dataset with our own collator: nothing to strip
        seed=seed,
    )
    pad_collator = DataCollatorWithPadding(tok)

    def collate(features):
        # tokenizer.pad cannot batch per-row label vectors (it tries to turn them into scalars),
        # so pad the text with the tokenizer and stack the labels ourselves.
        batch_labels = torch.tensor(np.stack([f.pop("labels") for f in features]), dtype=torch.float)
        batch = pad_collator(features)
        batch["labels"] = batch_labels
        return batch

    trainer = WeightedTrainer(
        model=model, args=args,
        train_dataset=DS(train_texts, Y_train), eval_dataset=DS(val_texts, Y_val),
        data_collator=collate, compute_metrics=compute_metrics,
    )
    trainer.train()
    out = Path(out_dir)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    # TransformerEmotionModel.load() reads meta.json, so write it now with default 0.5 thresholds;
    # run_training() overwrites it with thresholds tuned on the validation set.
    save_meta(out, "transformer", labels, [0.5] * len(labels),
              extra={"max_len": max_len, "base_model": base_model})
    return out


class TransformerEmotionModel(EmotionModel):
    backend = "transformer"

    def __init__(self, model, tokenizer, labels, thresholds, device="cpu",
                 max_len=MAX_LEN, batch_size=64):
        self.model, self.tok = model, tokenizer
        self.labels = list(labels)
        self.thresholds = np.asarray(thresholds)
        self.device, self.max_len, self.batch_size = device, max_len, batch_size

    @classmethod
    def load(cls, model_dir, device=None, quantize=False, **kw):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        meta = read_meta(model_dir)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        if quantize:  # int8 dynamic quantisation, CPU only; measured 1.19x faster, -0.004 micro-F1 (README)
            model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            device = "cpu"
        model.to(device)
        return cls(model, AutoTokenizer.from_pretrained(model_dir), meta["labels"],
                   meta["thresholds"], device=device, **kw)

    def predict_proba(self, texts) -> np.ndarray:
        import torch

        texts = list(texts)
        order = np.argsort([len(t) for t in texts])  # similar lengths per batch => less padding
        out = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i:i + self.batch_size]
                enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt").to(self.device)
                out[idx] = torch.sigmoid(self.model(**enc).logits).cpu().numpy()
        return out

    def save_thresholds(self, model_dir):
        save_meta(model_dir, self.backend, self.labels, self.thresholds,
                  extra={"max_len": self.max_len})
