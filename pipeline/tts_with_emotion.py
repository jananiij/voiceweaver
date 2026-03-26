# pipeline/tts_with_emotions.py

import os
import re
from transformers import pipeline
from .voice_effects import AudioSegment, apply_effect
from gtts import gTTS
import tempfile

# Load model once in GPU
classifier = pipeline(
    "text-classification",
    model="../models/emotion_v2",
    return_all_scores=True,
    device=0,          # GPU
    batch_size=16      # Faster inference
)

OPTIMAL_THRESHOLDS = {
    "anger": 0.22, "fear": 0.18, "disappointment": 0.18, "annoyance": 0.24,
    "disgust": 0.33, "disapproval": 0.12, "admiration": 0.30,
    "amusement": 0.32, "approval": 0.28, "caring": 0.26, "curiosity": 0.30,
    "desire": 0.33, "excitement": 0.35, "gratitude": 0.27, "joy": 0.35,
    "neutral": 0.30, "confusion": 0.25,
}

EMOTION_VOICE = {
    "admiration": {"lang": "en", "tld": "co.uk", "slow": False, "effect": "bright"},
    "amusement": {"lang": "en", "tld": "com.au", "slow": False, "effect": "bright"},
    "anger": {"lang": "en", "tld": "com", "slow": False, "effect": "heavy"},
    "annoyance": {"lang": "en", "tld": "com", "slow": False, "effect": "fast"},
    "approval": {"lang": "en", "tld": "com", "slow": False, "effect": "sharp"},
    "disgust": {"lang": "en", "tld": "com", "slow": False, "effect": "harsh"},
    "disappointment": {"lang": "en", "tld": "com", "slow": True, "effect": "sigh"},
    "disapproval": {"lang": "en", "tld": "com", "slow": False, "effect": "harsh"},
    "fear": {"lang": "en", "tld": "com", "slow": False, "effect": "shaky"},
    "excitement": {"lang": "en", "tld": "com.au", "slow": False, "effect": "fast"},
    "curiosity": {"lang": "en", "tld": "com", "slow": False, "effect": "bright"},
    "confusion": {"lang": "en", "tld": "com", "slow": False, "effect": "sharp"},
    "gratitude": {"lang": "en", "tld": "com", "slow": True, "effect": "warm"},
    "caring": {"lang": "en", "tld": "com", "slow": True, "effect": "warm"},
    "joy": {"lang": "en", "tld": "co.uk", "slow": False, "effect": "fast"},
    "neutral": {"lang": "en", "tld": "com", "slow": False, "effect": None},
}

#HELPER FUNCTIONS 


def split_into_sentences(text):
    return re.split(r'(?<=[.!?])\s+', text.strip())


def predict_emotion(sentence):
    # GPU prediction — FAST
    result = classifier(sentence)[0]
    result_sorted = sorted(result, key=lambda x: x["score"], reverse=True)

    top3 = result_sorted[:3]
    best_emo = top3[0]["label"]
    best_score = top3[0]["score"]

    # Smooth if close
    if (top3[0]["score"] - top3[1]["score"]) < 0.10:
        best_emo = "neutral"

    # Threshold check
    if best_score < OPTIMAL_THRESHOLDS.get(best_emo, 0.5):
        best_emo = "neutral"

    return best_emo, round(best_score, 3)


# OPTIMIZED AUDIOBOOK TTS


def speak_with_emotion(text, output_path):
    sentences = split_into_sentences(text)

    # Start buffer
    combined_audio = AudioSegment.silent(duration=300)

    # TEMP DIR 
    with tempfile.TemporaryDirectory() as temp_dir:
        for i, sentence in enumerate(sentences, 1):
            if not sentence.strip():
                continue

            # Emotion prediction
            emo, score = predict_emotion(sentence)
            params = EMOTION_VOICE.get(emo, EMOTION_VOICE["neutral"])

            # GENERATE TTS (gTTS)
            temp_file = os.path.join(temp_dir, f"part_{i}.mp3")
            gTTS(
                text=sentence,
                lang=params["lang"],
                tld=params["tld"],
                slow=params["slow"]
            ).save(temp_file)
            audio = AudioSegment.from_mp3(temp_file)
            if params.get("effect"):
                audio = apply_effect(temp_file, params["effect"])
            combined_audio += audio + AudioSegment.silent(duration=250)
        combined_audio.export(output_path, format="mp3")
    print(f"\nAudiobook saved at: {output_path}")
