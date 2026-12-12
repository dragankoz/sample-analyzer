"""Quick check: run the CPU worker on a few files and print the key decisions."""

import sys
import time
from pathlib import Path

from sa.worker import analyze_file

ROOT = Path("/mnt/j/Wav")
PACK = "Black.Octopus.Sound.Melodic.Deep.House.(SCENE)-DISCOVER"
FILES = [
    "_(WAVs)_Bass_Loops/MDH_120_C#min_BassLoop_26.wav",
    "_(WAVs)_Drum_(One-Shots)/_(WAVs)_Kicks/MDH_Short_Kick_G#_14.wav",
    "_(WAVs)_Music_(One-Shots)/MDH_Soft_Lead_C4_04.wav",
    "_(WAVs)_Drum_Loops/MDH_120_Drum_Loop_11.wav",
]


def v(rec, sec, key):
    f = rec.get(sec, {}).get(key)
    if not f:
        return None
    return f"{f.get('value')!r} ({f.get('confidence')}, {f.get('source')})"


for rel in sys.argv[1:] or FILES:
    p = ROOT / PACK / rel
    t = time.time()
    r = analyze_file(str(p), str(p.relative_to(ROOT)).replace("/", "\\"))
    print(f"\n=== {rel}  [{time.time() - t:.2f}s]")
    if r.get("error"):
        print("ERROR", r["error"], r.get("traceback"))
        continue
    for sec, key in [("metadata", "type"), ("metadata", "category_from_names"), ("metadata", "bpm"), ("loop", "bar_count"),
                     ("loop", "swing_percent"), ("loop", "audio_tempo"), ("pitch", "key"), ("pitch", "root_note"),
                     ("pitch", "kick_body_pitch"), ("technical", "lufs"), ("technical", "true_peak_dbtp"),
                     ("technical", "stereo_width"), ("technical", "mono_compatibility"), ("technical", "bandwidth_cutoff_hz"),
                     ("technical", "loop_point_click"), ("envelope", "attack_ms"), ("envelope", "decay_ms"),
                     ("envelope", "percussive_ratio"), ("envelope", "onset_count"), ("timbre", "brightness"),
                     ("timbre", "band_energy"), ("timbre", "reverb"), ("timbre", "saturation")]:
        val = v(r, sec, key)
        if val is not None:
            print(f"  {sec}.{key}: {val[:160]}")
    print("  review:", r.get("review"))
    print("  chromaprint:", bool(r["ml"]["chromaprint"]["value"]), "| clip", r["_clap_clip"].shape)
