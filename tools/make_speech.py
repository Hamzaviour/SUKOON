"""Record the two fixed Urdu messages as sound files for the app.  Run: python tools/make_speech.py

Uses facebook/mms-tts-urd-script_arabic (licence CC-BY-NC-4.0, so not for commercial use). Only the fixed texts in
sukoon/safety.py are spoken, never a student's words. Run it again after changing those texts, then listen to both files.
"""
import sys
import wave
from pathlib import Path

import torch
from transformers import AutoTokenizer, VitsModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sukoon.safety import MESSAGE, SUPPORT, spoken  # noqa: E402

NAME = "facebook/mms-tts-urd-script_arabic"
PAUSE = 0.45        # seconds of silence between sentences


def main():
    tok, model = AutoTokenizer.from_pretrained(NAME), VitsModel.from_pretrained(NAME).eval()
    model.speaking_rate = 0.9
    rate = model.config.sampling_rate
    out = ROOT / "web/public"
    for name, text in (("message", MESSAGE["ur"]), ("support", SUPPORT["ur"])):
        parts = []
        for sentence in spoken(text):
            torch.manual_seed(0)
            with torch.no_grad():
                parts += [model(**tok(sentence, return_tensors="pt")).waveform[0], torch.zeros(int(PAUSE * rate))]
        sound = torch.cat(parts)
        sound = (sound / sound.abs().max() * 0.9 * 32767).short()
        with wave.open(str(out / f"{name}-ur.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(sound.numpy().tobytes())
        print(f"{name}-ur.wav", round(len(sound) / rate, 1), "seconds")


if __name__ == "__main__":
    main()
