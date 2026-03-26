# pipeline/main.py
from pdf_to_text import pdf_to_sentences
from tts_with_emotion import speak_with_emotion
from pydub import AudioSegment
import os
import argparse

def create_audiobook(pdf_path, output_mp3="../output/emotional_audiobook.mp3"):
    print(f"Reading PDF: {pdf_path}")
    sentences = pdf_to_sentences(pdf_path)
    print(f"Found {len(sentences)} sentences.")
    
    segments = []
    for i, sent in enumerate(sentences):
        print(f"[{i+1}/{len(sentences)}] Processing: {sent[:50]}...")
        temp_path = f"temp_{i}.mp3"
        speak_with_emotion(sent, temp_path)
        segments.append(AudioSegment.from_mp3(temp_path))
        os.remove(temp_path)
    
    print("Combining audio...")
    final = segments[0]
    for seg in segments[1:]:
        final += AudioSegment.silent(duration=500) + seg  # 0.5s pause
    
    print(f"Saving to {output_mp3}")
    os.makedirs(os.path.dirname(output_mp3), exist_ok=True)
    final.export(output_mp3, format="mp3")
    print("DONE! Emotional audiobook ready.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to PDF")
    args = parser.parse_args()
    create_audiobook(args.pdf)