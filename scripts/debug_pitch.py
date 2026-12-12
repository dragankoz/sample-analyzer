import sys

import numpy as np
import soundfile as sf

from sa import dsp

for p in sys.argv[1:]:
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    m = x.mean(axis=1)
    m44 = dsp.resample(m, sr, 44100)
    _, internal = dsp.envelope(m, sr, m44)
    env_db = internal["env_db"]
    pk = int(np.argmax(env_db))
    print(p.rsplit("/", 1)[-1], "dur", round(m.size / sr, 2), "peak at", round(pk * internal["hop_s"], 3), "s")
    print("  pyin  :", dsp.pitch_pyin(m44, internal))
    print("  yinfft:", dsp.pitch_yinfft(m44, internal))
