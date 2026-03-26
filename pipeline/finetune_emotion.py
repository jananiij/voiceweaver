# pipeline/finetune_emotion.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import load_dataset
import numpy as np
import torch

# -------------------------------------------------
# 1. Load GoEmotions (58k Reddit comments)
# -------------------------------------------------
dataset = load_dataset("go_emotions")

# -------------------------------------------------
# 2. 17 emotions – continuous IDs (0–16)
# -------------------------------------------------
EMOTION_MAP = {
    0: "admiration",   1: "amusement",   2: "anger",      3: "annoyance",
    4: "approval",     5: "caring",      6: "confusion",  7: "curiosity",
    8: "desire",       9: "disappointment", 10: "disapproval",
    11: "disgust",    12: "excitement", 13: "fear",      14: "gratitude",
    15: "joy",        16: "neutral"
}
id2label = {i: EMOTION_MAP[i] for i in range(len(EMOTION_MAP))}
label2id = {v: k for k, v in id2label.items()}

# -------------------------------------------------
# 3. Filter to 17 emotions (multi-label → single-label)
# -------------------------------------------------
original_to_new = {old: new for new, old in enumerate(EMOTION_MAP.keys())}

def filter_labels(example):
    old_labels = example["labels"]
    new_labels = [original_to_new[l] for l in old_labels if l in original_to_new]
    example["labels"] = new_labels[0] if new_labels else 16  # neutral
    return example

dataset = dataset.map(filter_labels)

# -------------------------------------------------
# 4. Tokenize (max 128 → fits RTX 3050 4GB)
# -------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )

dataset = dataset.map(tokenize, batched=True)
dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# -------------------------------------------------
# 5. Model – Fixed Line!
# -------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id
)

# -------------------------------------------------
# 6. Training Settings (Safe for 4GB VRAM)
# -------------------------------------------------
args = TrainingArguments(
    output_dir="../models/emotion_distilbert",
    eval_strategy="epoch",           # ← FIXED
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    push_to_hub=False,
    fp16=True,  # ← NOW SAFE TO ENABLE (faster on RTX 3050)
    logging_dir="../logs",
    report_to=[],
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = (preds == labels).mean()
    return {"accuracy": acc}

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    compute_metrics=compute_metrics,
)

# -------------------------------------------------
# 7. TRAIN (30–40 mins on RTX 3050)
# -------------------------------------------------
trainer.train()

# -------------------------------------------------
# 8. SAVE
# -------------------------------------------------
trainer.save_model("../models/emotion_distilbert")
tokenizer.save_pretrained("../models/emotion_distilbert")
print("Model saved to ../models/emotion_distilbert")