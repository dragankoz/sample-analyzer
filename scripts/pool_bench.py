"""Measure worker-pool throughput and CPU cost without CLAP: python pool_bench.py <workers>."""

import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path

from sa.pack import _job, discover, rel_win

ROOT = Path("/mnt/j/Wav")
PACK = ROOT / "Black.Octopus.Sound.Melodic.Deep.House.(SCENE)-DISCOVER"

if __name__ == "__main__":
    n = int(sys.argv[1])
    files = discover(PACK)
    jobs = [(str(f), rel_win(f, ROOT), None, None) for f in files]
    t = time.time()
    pool = mp.get_context("spawn").Pool(n, maxtasksperchild=100)
    first = None
    for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
        if i == 0:
            first = time.time() - t
    wall = time.time() - t
    pool.close()
    pool.join()
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(f"{n:2d} workers  OMP={os.environ.get('OMP_NUM_THREADS')}  first result {first:.1f}s  wall {wall:.1f}s  "
          f"{len(jobs) / wall:.1f} files/s  user {ru.ru_utime:.0f}s  sys {ru.ru_stime:.0f}s  "
          f"cpu/file {(ru.ru_utime + ru.ru_stime) / len(jobs):.2f}s")
