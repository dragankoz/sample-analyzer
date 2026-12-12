"""Time Whisper alone on the first N vocal files of a pack, at batch sizes 8 and 16."""

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from sa.ml.whisper import Whisper

pack, n = Path(sys.argv[1]), int(sys.argv[2])
files = sorted(p for p in pack.rglob("*.wav") if "vocal" in p.name.lower())[:n]
clips = []
for p in files:
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    clips.append(soxr.resample(x.mean(1), sr, 16000)[: 30 * 16000].astype(np.float32))
clips.sort(key=len)
w = Whisper()
w.transcribe(clips[:2], 32)  # warm-up
for bs in (8, 16):
    torch.cuda.synchronize()
    t = time.time()
    out = []
    for i in range(0, len(clips), bs):
        b = clips[i:i + bs]
        out += w.transcribe(b, max_new_tokens=min(96, int(16 + 5 * max(len(c) for c in b) / 16000)))
    torch.cuda.synchronize()
    print(f"batch {bs}: {len(clips)} clips in {time.time() - t:.1f}s = {(time.time() - t) / len(clips):.2f} s/clip;"
          f" langs {sorted({o['language'] for o in out if o['language']})}, with words {sum(o['has_words'] for o in out)}")
print("GPU memory peak", round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB")
