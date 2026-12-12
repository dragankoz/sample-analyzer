"""Command line: sa pack <folder> | sa library <root> | sa file <path>."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_ROOT = "/mnt/j/Wav"
# Stage 2 needs its own environment (its torch/transformers/basic-pitch pins conflict with stage 1's).
STAGE2_PYTHON = Path(__file__).resolve().parents[1] / ".venv-s2" / "bin" / "python"


def run_stage2(root: Path, packs: list[str] | None, redo: bool = False) -> int:
    """Run stage 2 in .venv-s2 as a child process (models load once for all the packs)."""
    if not STAGE2_PYTHON.exists():
        print(f"stage 2 environment not found: {STAGE2_PYTHON}", file=sys.stderr)
        return 1
    cmd = [str(STAGE2_PYTHON), "-m", "sa.ml.stage2", "--root", str(root)]
    if redo:
        cmd.append("--redo")
    if packs is not None:
        if not packs:
            return 0
        cmd += ["--only", *packs]
    sys.stderr.flush()
    return subprocess.run(cmd, cwd=STAGE2_PYTHON.parents[2]).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sa", description="Sample library analyzer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack", help="analyze one pack folder")
    p.add_argument("folder")
    p.add_argument("--root", default=DEFAULT_ROOT, help="library root (paths are stored relative to it)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--keep-old-meta", action="store_true", help="don't delete the old tool's meta.json")
    p.add_argument("--stage2", action="store_true",
                   help="then run stage 2 (EffNet, MERT, Whisper, Basic Pitch, ADTOF) in .venv-s2")

    lib = sub.add_parser("library", help="analyze every pack folder under the root")
    lib.add_argument("--root", default=DEFAULT_ROOT)
    lib.add_argument("--workers", type=int, default=16)
    lib.add_argument("--redo", action="store_true", help="re-analyze packs that already have metadata.json")
    lib.add_argument("--stage2", action="store_true",
                     help="then run stage 2 in .venv-s2 on the same packs (skips packs that have it, unless --redo)")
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
            runner.close()
            if a.stage2:
                # Stage 1 just rewrote metadata.json, so stage 2 runs without --redo.
                return run_stage2(root, [folder.name])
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
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    log(f"  FAILED: {type(e).__name__}: {e}")
            log(f"library done in {(time.time() - t0) / 3600:.1f} h, {failed} packs failed")
            runner.close()
            if a.stage2:
                # Stage 2 skips packs that already have it (unless --redo), so it covers the same packs.
                rc = run_stage2(root, [d.name for d in packs] if a.only else None, redo=a.redo)
                return 1 if failed or rc else 0
            return 1 if failed else 0
        return 1
    finally:
        runner.close()


if __name__ == "__main__":
    sys.exit(main())
