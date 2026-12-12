"""Raw read throughput from the library: python io_bench.py <threads> <block_kb> [limit]."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sa.pack import discover

PACK = Path("/mnt/j/Wav/Black.Octopus.Sound.Melodic.Deep.House.(SCENE)-DISCOVER")
threads, block = int(sys.argv[1]), int(sys.argv[2]) * 1024
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
files = discover(PACK)[:limit]


def read(p: Path) -> int:
    n = 0
    with open(p, "rb", buffering=0) as f:
        while True:
            b = f.read(block)
            if not b:
                return n
            n += len(b)


t = time.time()
with ThreadPoolExecutor(threads) as ex:
    total = sum(ex.map(read, files))
el = time.time() - t
print(f"threads {threads:2d} block {block // 1024:5d} KB: {len(files)} files {total / 1e6:.0f} MB in {el:.1f}s = "
      f"{total / 1e6 / el:.1f} MB/s, {len(files) / el:.1f} files/s")
