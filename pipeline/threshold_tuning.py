# pipeline/threshold_tuning_fast.py
from transformers import pipeline
from datasets import load_dataset
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------------------------
# 1. Load Model + Data
# -------------------------------------------------
print("Loading model with batching...")
classifier = pipeline(
    "text-classification",
    model="../models/emotion_v2",
    return_all_scores=True,
    device=0,
    batch_size=32  # ← BATCHED = FAST
)

dataset = load_dataset("go_emotions", split="validation")

EMOTION_MAP = {0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance", 4: "approval",
               5: "caring", 6: "confusion", 7: "curiosity", 8: "desire", 9: "disappointment",
               10: "disapproval", 11: "disgust", 12: "excitement", 13: "fear", 14: "gratitude",
               15: "joy", 16: "neutral"}
id2label = {i: v for i, v in enumerate(EMOTION_MAP.values())}

# -------------------------------------------------
# 2. True Labels (multi-hot)
# -------------------------------------------------
original_to_new = {old: new for new, old in enumerate(EMOTION_MAP.keys())}

def to_multihot(ex):
    labels = [original_to_new.get(l, 16) for l in ex["labels"]]
    multihot = [0] * 17
    for l in labels:
        if l < 17:
            multihot[l] = 1
    return multihot

true_labels = np.array([to_multihot(ex) for ex in dataset])

# -------------------------------------------------
# 3. BATCHED INFERENCE (30 seconds)
# -------------------------------------------------
print("Running batched inference on validation set...")
results = classifier(dataset["text"], batch_size=32)

all_probs = []
for result in results:
    prob_dict = {r["label"]: r["score"] for r in result}
    probs = [prob_dict.get(id2label[i], 0.0) for i in range(17)]
    all_probs.append(probs)

all_probs = np.array(all_probs)

# -------------------------------------------------
# 4. Threshold Tuning
# -------------------------------------------------
thresholds = np.linspace(0.1, 0.9, 81)
results_dict = {}

print("Computing F1 curves...")
for i, emotion in id2label.items():
    y_true = true_labels[:, i]
    y_prob = all_probs[:, i]
    
    f1s = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
    
    best_idx = np.argmax(f1s)
    results_dict[emotion] = {
        "thresholds": thresholds,
        "f1": np.array(f1s),
        "best_thresh": thresholds[best_idx],
        "best_f1": f1s[best_idx]
    }

# -------------------------------------------------
# 5. PLOT: NEGATIVE EMOTIONS
# -------------------------------------------------
negative = ["anger", "fear", "disappointment", "annoyance", "disgust", "disapproval"]
plt.figure(figsize=(12, 8))
for emo in negative:
    data = results_dict[emo]
    plt.plot(data["thresholds"], data["f1"], 
             label=f"{emo} → {data['best_thresh']:.2f} (F1={data['best_f1']:.3f})", 
             linewidth=2)

plt.title("Negative Emotions: F1 vs Threshold", fontsize=16)
plt.xlabel("Threshold")
plt.ylabel("F1 Score")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("threshold_negative_fast.png", dpi=150)
plt.show()

# -------------------------------------------------
# 6. PRINT OPTIMAL THRESHOLDS
# -------------------------------------------------
print("\n" + "="*60)
print("OPTIMAL THRESHOLDS (MAX F1) - NEGATIVE EMOTIONS")
print("="*60)
for emo in negative:
    d = results_dict[emo]
    print(f"{emo:15} → Threshold: {d['best_thresh']:.2f} | F1: {d['best_f1']:.3f}")