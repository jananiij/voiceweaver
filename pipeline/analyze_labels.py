from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from datasets import load_dataset
from sklearn.metrics import f1_score, precision_score, recall_score
import torch
import numpy as np

# -------------------------------------------------
# 1. Load Dataset
# -------------------------------------------------
dataset = load_dataset("go_emotions")

# Same 17 emotion subset
EMOTION_MAP = {0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance", 4: "approval",
               5: "caring", 6: "confusion", 7: "curiosity", 8: "desire", 9: "disappointment",
               10: "disapproval", 11: "disgust", 12: "excitement", 13: "fear", 14: "gratitude",
               15: "joy", 16: "neutral"}
id2label = {i: v for i, v in enumerate(EMOTION_MAP.values())}
label2id = {v: i for i, v in id2label.items()}
original_to_new = {old: new for new, old in enumerate(EMOTION_MAP.keys())}

# Filter + multi-hot encode
def filter_labels(ex):
    labels = [original_to_new[l] for l in ex["labels"] if l in original_to_new]
    ex["labels"] = labels if labels else [16]
    return ex

def to_multihot(ex):
    multihot = [0] * 17
    for l in ex["labels"]:
        multihot[l] = 1
    ex["labels"] = multihot
    return ex

dataset = dataset.map(filter_labels)
dataset = dataset.map(to_multihot)

# -------------------------------------------------
# 2. Tokenize
# -------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained("../models/emotion_v2")

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

dataset = dataset.map(tokenize, batched=True)

# -------------------------------------------------
# 3. Collate Function
# -------------------------------------------------
def collate_fn(batch):
    input_ids = torch.stack([torch.tensor(item["input_ids"], dtype=torch.long) for item in batch])
    attention_mask = torch.stack([torch.tensor(item["attention_mask"], dtype=torch.long) for item in batch])
    labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

# -------------------------------------------------
# 4. Load Model
# -------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained("../models/emotion_v2")

trainer = Trainer(
    model=model,
    data_collator=collate_fn,
)

# -------------------------------------------------
# 5. Predictions
# -------------------------------------------------
print("Evaluating per-label performance...")
predictions = trainer.predict(dataset["validation"])
probs = torch.sigmoid(torch.from_numpy(predictions.predictions))
preds = (probs > 0.5).int().numpy()
labels = predictions.label_ids

# -------------------------------------------------
# 6. Per-label Metrics
# -------------------------------------------------
f1s = f1_score(labels, preds, average=None)
precisions = precision_score(labels, preds, average=None, zero_division=0)
recalls = recall_score(labels, preds, average=None, zero_division=0)

# -------------------------------------------------
# 7. Print Summary
# -------------------------------------------------
print("\n✅ Per-Emotion Performance:\n")
for i, label in id2label.items():
    print(f"{label:<15} | F1: {f1s[i]:.3f} | Precision: {precisions[i]:.3f} | Recall: {recalls[i]:.3f}")

print("\nMacro F1:", f1_score(labels, preds, average="macro"))
print("Micro F1:", f1_score(labels, preds, average="micro"))
