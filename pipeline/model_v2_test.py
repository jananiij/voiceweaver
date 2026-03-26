# test_v2.py
from transformers import pipeline

classifier = pipeline("text-classification", model="../models/emotion_v2", return_all_scores=True)
result = classifier("I can't believe how amazing this is!")
print({r["label"]: round(r["score"], 3) for r in result[0]})
print(classifier("I'm so happy!"))           # → joy: 0.95+
print(classifier("This is disgusting."))     # → disgust: 0.90+
print(classifier("I'm terrified!"))          # → fear: 0.92+
print(classifier("Thank you so much."))      # → gratitude: 0.88+