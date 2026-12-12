"""Command line: sa pack <folder> | sa library <root> | sa file <path>."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_ROOT = "/mnt/j/Wav"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sa", description="Sample library analyzer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack", help="analyze one pack folder")
    p.add_argument("folder")
    p.add_argument("--root", default=DEFAULT_ROOT, help="library root (paths are stored relative to it)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--keep-old-meta", action="store_true", help="don't delete the old tool's meta.json")
    p.add_argument("--stage2", action="store_true", help="also run the heavy models (MERT, Basic Pitch, drums, genre, Whisper)")

    lib = sub.add_parser("library", help="analyze every pack folder under the root")
    lib.add_argument("--root", default=DEFAULT_ROOT)
    lib.add_argument("--workers", type=int, default=16)
    lib.add_argument("--redo", action="store_true", help="re-analyze packs that already have metadata.json")
    lib.add_argument("--stage2", action="store_true")
    lib.add_argument("--only", nargs="*", help="pack folder names to include")

    f = sub.add_parser("file", help="analyze one file and print the record (debugging)")
    f.add_argument("path")
    f.add_argument("--root", default=DEFAULT_ROOT)

    a = ap.parse_args(argv)
    root = Path(a.root)

    if a.cmd == "file":
        from .worker import analyze_file

        path = Path(a.path).resolve()
        rec = analyze_file(str(path), str(path.relative_to(root)).replace("/", "\\"))
        rec.pop("_clap_clip", None)
        print(json.dumps(rec, indent=1, ensure_ascii=False, default=str))
        return 0

    from .pack import ANALYSIS_DIR, NEW_META, PackRunner, log

    runner = PackRunner(root, workers=a.workers)
    try:
        if a.cmd == "pack":
            folder = Path(a.folder)
            if not folder.is_absolute():
                folder = root / folder
            runner.run(folder, delete_old_meta=not a.keep_old_meta)
            if a.stage2:
                from .ml.stage2 import run_stage2

                run_stage2(root, folder)
            return 0

        if a.cmd == "library":
            packs = sorted(d for d in root.iterdir() if d.is_dir() and d.name != ANALYSIS_DIR and not d.name.startswith("."))
            if a.only:
                packs = [d for d in packs if d.name in set(a.only)]
            t0 = time.time()
            failed = 0
            for i, d in enumerate(packs, 1):
                if not a.redo and (d / NEW_META).exists():
                    log(f"[{i}/{len(packs)}] {d.name}: already analyzed, skipping")
                    continue
                log(f"[{i}/{len(packs)}] {d.name}")
                try:
                    runner.run(d)
                    if a.stage2:
                        from .ml.stage2 import run_stage2

                        run_stage2(root, d)
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    log(f"  FAILED: {type(e).__name__}: {e}")
            log(f"library done in {(time.time() - t0) / 3600:.1f} h, {failed} packs failed")
            return 1 if failed else 0
        return 1
    finally:
        runner.close()


if __name__ == "__main__":
    sys.exit(main())
