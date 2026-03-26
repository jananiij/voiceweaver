# pipeline/finetune_v2.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import load_dataset
import torch
import numpy as np
from sklearn.metrics import f1_score

# -------------------------------------------------
# 1. Load GoEmotions
# -------------------------------------------------
dataset = load_dataset("go_emotions")

# -------------------------------------------------
# 2. 17 emotions
# -------------------------------------------------
EMOTION_MAP = {0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance", 4: "approval",
               5: "caring", 6: "confusion", 7: "curiosity", 8: "desire", 9: "disappointment",
               10: "disapproval", 11: "disgust", 12: "excitement", 13: "fear", 14: "gratitude",
               15: "joy", 16: "neutral"}
id2label = {i: v for i, v in enumerate(EMOTION_MAP.values())}
label2id = {v: i for i, v in id2label.items()}

original_to_new = {old: new for new, old in enumerate(EMOTION_MAP.keys())}

# -------------------------------------------------
# 3. Keep all valid emotions
# -------------------------------------------------
def filter_labels(ex):
    labels = [original_to_new[l] for l in ex["labels"] if l in original_to_new]
    ex["labels"] = labels if labels else [16]
    return ex

dataset = dataset.map(filter_labels)

# -------------------------------------------------
# 4. Tokenize
# -------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

dataset = dataset.map(tokenize, batched=True)

# -------------------------------------------------
# multi hot-> list of int 
# -------------------------------------------------
def to_multihot(ex):
    labels = ex["labels"]
    multihot = [0] * 17
    for l in labels:
        multihot[l] = 1
    ex["labels"] = multihot
    return ex

dataset = dataset.map(to_multihot)


# -------------------------------------------------
# collate funciton
# -------------------------------------------------
def collate_fn(batch):
    input_ids = torch.stack([torch.tensor(item["input_ids"], dtype=torch.long) for item in batch])
    attention_mask = torch.stack([torch.tensor(item["attention_mask"], dtype=torch.long) for item in batch])
    labels = [item["labels"] for item in batch]
    labels = torch.tensor(labels, dtype=torch.float)  # ← FIXED (was long before)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


# -------------------------------------------------
#  Model
# -------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    "distilroberta-base",
    num_labels=17,
    problem_type="multi_label_classification",
    id2label=id2label,
    label2id=label2id
)

# -------------------------------------------------
#  Training Args
# -------------------------------------------------
args = TrainingArguments(
    output_dir="../models/emotion_v2",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    num_train_epochs=5,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    fp16=True,
    logging_steps=100,
    report_to=[],
)

# -------------------------------------------------
# Metrics
# -------------------------------------------------
def compute_metrics(p):
    probs = torch.sigmoid(torch.from_numpy(p.predictions))
    preds = (probs > 0.5).int().numpy()
    labels = p.label_ids
    return {"f1": f1_score(labels, preds, average="micro")}

# -------------------------------------------------
# 11. Trainer
# -------------------------------------------------
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    compute_metrics=compute_metrics,
    data_collator=collate_fn,
)

# -------------------------------------------------
# 12. TRAIN
# -------------------------------------------------
trainer.train()

# -------------------------------------------------
# 13. SAVE
# -------------------------------------------------
trainer.save_model("../models/emotion_v2")
tokenizer.save_pretrained("../models/emotion_v2")
print("Model saved to ../models/emotion_v2")

