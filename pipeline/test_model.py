# test_model.py
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="../models/emotion_distilbert",
    return_all_scores=False
)

text = "This is magic, said the child."
result = classifier(text)
print(result)
# Output: [{'label': 'joy', 'score': 0.98}]