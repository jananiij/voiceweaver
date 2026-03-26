# pipeline/test_emotions.py
from tts_with_emotion import speak_with_emotion
import os

# Folder to store samples
os.makedirs("emotion_samples", exist_ok=True)

# Short, distinct lines to test each emotion
samples = {
    "anger": [
        "How many times do I have to tell you this?",
        "This is completely unacceptable!"
    ],
    "annoyance": [
        "Ugh, not this problem again.",
        "Can we please just move on already?"
    ],
    "disappointment": [
        "I really expected better from you.",
        "That didn’t go the way I hoped.",
        "Failing the final exams was a bitter disappointment for me."
    ],
    "disapproval": [
        "That was not the right thing to do.",
        "You should have known better."
    ],
    "disgust": [
        "That’s absolutely revolting.",
        "Eww, I can’t even look at it."
    ],
    "fear": [
        "Did you hear that noise just now?",
        "I don’t think we should go in there.",
        "The fear in her eyes showed how scared she was."
    ],
    "caring": [
        "Hey, it’s okay. I’m right here.",
        "Take a deep breath, you’re safe now."
    ],
    "amusement": [
        "Haha, that’s actually hilarious!",
        "You really said that? No way!"
    ],
    "admiration": [
        "That was absolutely brilliant.",
        "You make it look so effortless."
    ],
    "joy": [
        "This is the best day ever!",
        "I can’t stop smiling right now."
    ],
    "gratitude": [
        "Thank you so much, it means a lot.",
        "I don’t know what I’d do without you."
    ],
    "approval": [
        "Now that’s what I call impressive.",
        "You handled that perfectly."
    ],
    "confusion": [
        "Wait… what just happened?",
        "That doesn’t make any sense."
    ],
    "curiosity": [
        "Hmm, I wonder how that works.",
        "That’s interesting… tell me more."
    ],
    "desire": [
        "I can’t stop thinking about it.",
        "It’s everything I’ve ever wanted."
    ],
    "excitement": [
        "Let’s go! This is so awesome!",
        "This is going to be amazing!"
    ],
    "neutral": [
        "The meeting starts at 10 a.m.",
        "She went to the store to buy some milk."
    ],
}

# Generate audio for each emotion
for emotion, lines in samples.items():
    for i, line in enumerate(lines, start=1):
        out_path = os.path.join("emotion_samples", f"{emotion}_{i}.mp3")
        print(f"\n▶ Generating {emotion}_{i}.mp3")
        speak_with_emotion(line, out_path)

print("\n✅ All emotion test clips generated in /emotion_samples/")
