#pipeline/voice_effects.py 
from gtts import gTTS
from pydub import AudioSegment
from pydub.effects import normalize
import numpy as np
import os

def pitch_shift(audio, semitones):
    """Shift pitch up/down by N semitones."""
    new_sample_rate = int(audio.frame_rate * (2 ** (semitones / 12)))
    shifted = audio._spawn(audio.raw_data, overrides={'frame_rate': new_sample_rate})
    return shifted.set_frame_rate(audio.frame_rate)

def speed_change(audio, factor):
    """Change playback speed (1.2 = faster, 0.8 = slower)."""
    altered = audio._spawn(audio.raw_data, overrides={
        "frame_rate": int(audio.frame_rate * factor)
    })
    return altered.set_frame_rate(audio.frame_rate)

def apply_effect(audio_path, effect):
    audio = AudioSegment.from_mp3(audio_path)

    if effect == "tremor":
        samples = np.array(audio.get_array_of_samples())
        trem = np.sin(np.linspace(0, 50, len(samples))) * 0.3 + 1
        samples = (samples * trem).astype(np.int16)
        audio = audio._spawn(samples)

    elif effect == "shaky":
        audio = speed_change(audio, 1.1).low_pass_filter(3500)

    elif effect == "sigh":
        audio = speed_change(audio, 0.85).low_pass_filter(1000).apply_gain(-2)

    elif effect == "grumble":
        audio = audio.low_pass_filter(800).apply_gain(+3)

    elif effect == "harsh":
        audio = audio.high_pass_filter(800).apply_gain(+2)

    elif effect == "fast":
        audio = speed_change(audio, 1.25)

    elif effect == "bright":
        audio = pitch_shift(audio, 3)

    elif effect == "heavy":
        audio = audio.low_pass_filter(600).apply_gain(+4)

    elif effect == "warm":
        audio = audio.low_pass_filter(1500).apply_gain(+1)

    elif effect == "sharp":
        audio = audio.high_pass_filter(1500).apply_gain(+1)

    audio = normalize(audio)
    return audio
