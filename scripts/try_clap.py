"""Check CLAP loads on the GPU and gives sensible zero-shot labels."""

import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from sa import dsp
from sa.ml.clap import Clap

ROOT = Path("/mnt/j/Wav/Black.Octopus.Sound.Melodic.Deep.House.(SCENE)-DISCOVER")
FILES = [
    "_(WAVs)_Bass_Loops/MDH_120_C#min_BassLoop_26.wav",
    "_(WAVs)_Drum_(One-Shots)/_(WAVs)_Kicks/MDH_Short_Kick_G#_14.wav",
    "_(WAVs)_Music_(One-Shots)/MDH_Soft_Lead_C4_04.wav",
    "_(WAVs)_Drum_Loops/MDH_120_Drum_Loop_11.wav",
    "_(WAVs)_Bass_(One-Shots)/MDH_FM_Bass_C_06.wav",
]

t = time.time()
clap = Clap("cuda")
print(f"loaded in {time.time() - t:.1f}s, logit scale {clap.scale:.1f}, VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB")
clips = []
for f in FILES:
    x, sr = sf.read(str(ROOT / f), dtype="float32", always_2d=True)
    clips.append(dsp.resample(x.mean(axis=1)[: sr * 10], sr, 48000).astype(np.float16))
t = time.time()
e = clap.embed(clips)
print(f"embedded {len(clips)} in {time.time() - t:.2f}s, shape {e.shape}, norms {np.linalg.norm(e, axis=1).round(3)}")
for f, r in zip(FILES, clap.classify(e)):
    print(f"\n{f.rsplit('/', 1)[-1]}")
    print("  top:", [(c, round(p, 3)) for c, p in r["top"]])
    print("  tags:", [(t, round(z, 2)) for t, z in r["tags"]], " mood:", (r["mood"][0], round(r["mood"][1], 2)))
print("\ncosine matrix:\n", (e @ e.T).round(3))
