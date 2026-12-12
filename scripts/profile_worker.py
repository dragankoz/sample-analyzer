"""Profile analyze_file serially on a sample of files from the test pack."""

import cProfile
import os
import pstats
import random
import time
from pathlib import Path

from sa.pack import discover
from sa.worker import analyze_file

ROOT = Path("/mnt/j/Wav")
PACK = ROOT / "Black.Octopus.Sound.Melodic.Deep.House.(SCENE)-DISCOVER"
files = discover(PACK)
random.seed(1)
sample = random.sample(files, 40)
print("cpus:", os.cpu_count(), "affinity:", len(os.sched_getaffinity(0)))
analyze_file(str(sample[0]), str(sample[0].relative_to(ROOT)))  # warm up imports
t = time.time()
c0 = time.process_time()
pr = cProfile.Profile()
pr.enable()
for f in sample:
    analyze_file(str(f), str(f.relative_to(ROOT)))
pr.disable()
el = time.time() - t
print(f"{len(sample)} files serial: {el:.1f}s wall, {el / len(sample):.2f}s/file, cpu {time.process_time() - c0:.1f}s")
st = pstats.Stats(pr)
st.sort_stats("cumulative").print_stats(r"sa/|essentia|soxr|scipy\.signal|pyloudnorm|subprocess|ndimage", 30)
