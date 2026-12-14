#!/usr/bin/env python3
"""Read-only setup diagnostics. Does not silently download or activate a microphone."""

import subprocess
import sys
from pathlib import Path

from companion.config import model_ready
from companion.speech import FISH_MODEL, fish_model_ready

ROOT = Path(__file__).resolve().parents[1]
checks = {
    "Backend Python": ".venv/bin/python",
    "Dialogue runtime": ".runtime/omlx/bin/omlx",
    "Speech runtime": ".runtime/tts/bin/python",
    "Recognition runtime": ".runtime/nemo/bin/nemo-speech",
    "Quiet model": ".models/Qwen3.5-4B-4bit",
    "Everyday model": ".models/Qwen3.5-9B-4bit",
    "Final recognition model": ".models/Qwen3-ASR-1.7B-8bit",
    "Recognition model": ".models/nemotron-asr.gguf",
    "Voice model": f".models/{FISH_MODEL}",
    "Original voice reference": "characters/ari/voice.wav",
    "macOS app": "build/Local Companion.app/Contents/MacOS/Companion",
}


def main():
    missing = []
    for label, path in checks.items():
        target = ROOT / path
        found = (
            fish_model_ready(target)
            if label == "Voice model"
            else model_ready(target)
            if target.is_dir()
            else target.is_file()
        )
        print(f"{'OK     ' if found else 'MISSING'} {label}")
        if not found:
            missing.append(label)
    try:
        result = subprocess.run(["xcrun", "metal", "--version"], capture_output=True, check=False)
        metal = result.returncode == 0
    except FileNotFoundError:
        metal = False
    print(("OK     " if metal else "MISSING") + " Metal compiler")
    if not metal:
        print("Install Xcode and run xcodebuild -downloadComponent MetalToolchain.")
    for label, profile in (("Everyday model", "everyday"), ("Quiet model", "quiet")):
        if missing == [label]:
            print(
                f"To install just this model, run .venv/bin/python scripts/download_models.py {profile}"
            )
            print("The other dialogue model is installed. You can use it in Settings.")
            return 1
    if missing:
        print(
            "Run scripts/setup.sh --models, scripts/create_voice.py with the TTS Python, then scripts/build.sh."
        )
    elif metal:
        print("All required local components are installed.")
    return 1 if missing or not metal else 0


if __name__ == "__main__":
    sys.exit(main())
