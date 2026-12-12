"""Analyze one pack folder: run CPU workers in parallel, CLAP on the GPU, decide categories,
find duplicates, then write <pack>/metadata.json (atomically) and the embeddings sidecar.
"""

from __future__ import annotations

import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import __version__
from .fields import Candidate, F, decide
from .midi import MIDI_EXT, link_midi
from .music import camelot, keys_related
from .names import FAMILY
from .worker import GENERIC, analyze_file, sample_id

AUDIO_EXT = {".wav", ".wave", ".aif", ".aiff", ".aifc", ".rx2", ".mp3"}
ANALYSIS_DIR = "_analysis"
OLD_META = "meta.json"
NEW_META = "metadata.json"
SCHEMA = "sample-analyzer/1"

ABOUT = (
    "One entry per sample file below this pack folder. 'path' is relative to the library root and has no drive "
    "letter. Every analyzed property is a field {value, confidence 0..1, source}; 'alternatives' lists other "
    "sources' values. Notes use scientific pitch (MIDI 60 = C4; Ableton calls it C3). Keys use sharps. "
    "Values whose source starts with 'heuristic:' are rough estimates. Embeddings are not stored here; they are "
    "in _analysis/embeddings/<pack>/ and in the SQLite index."
)


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def discover(pack_dir: Path, exts: set[str] = AUDIO_EXT) -> list[Path]:
    files = []
    for root, dirs, names in os.walk(pack_dir):
        dirs[:] = [d for d in dirs if d != ANALYSIS_DIR and not d.startswith(".") and d != "__MACOSX"]
        for n in names:
            if n.startswith("._"):  # macOS resource-fork files, not audio
                continue
            p = Path(root) / n
            if p.suffix.lower() in exts:
                files.append(p)
    return sorted(files)


def apply_midi_links(recs: list[dict], links: list[dict]) -> None:
    """Attach each linked MIDI file to its loop and use its notes to cross-check the key."""
    by_id = {r["id"]: r for r in recs}
    for ln in links:
        r = by_id.get(ln.get("sample_id") or "")
        if not r:
            continue
        info = {k: ln.get(k) for k in ("path", "note_count", "length_beats", "lowest", "highest", "max_polyphony")}
        r.setdefault("loop", {})["pack_midi"] = F(info, ln["match_confidence"], f"pack MIDI file, {ln['match']}")
        mk = ln.get("key")
        if not mk:
            continue
        r.setdefault("pitch", {})["key_from_midi"] = F(mk["value"], mk["confidence"], "midi:krumhansl-kessler on the pack's MIDI notes",
                                                      runner_up=mk["runner_up"])
        key = r["pitch"].get("key")
        if not key:
            continue
        chordal = (ln.get("max_polyphony") or 0) >= 3
        changed = False
        if chordal and keys_related(key["value"], mk["value"]) not in ("same", "relative"):
            # The MIDI notes may side with the name's key against the audio detector: then the name wins.
            # (Not the other way round: MIDI and audio are the same notes, so their agreement is one opinion,
            # and the producer's label is usually right. That case is flagged below instead.)
            named = [a for a in key.get("alternatives") or []
                     if a["source"].startswith(("filename", "folder", "pack"))
                     and keys_related(a["value"], mk["value"]) in ("same", "relative")]
            if named:
                a = max(named, key=lambda x: x["confidence"])
                old = {"value": key["value"], "confidence": key["confidence"], "source": key["source"]}
                key = F(a["value"], 1 - (1 - a["confidence"]) * (1 - 0.5 * mk["confidence"]), a["source"],
                        agreeing_sources=["pack MIDI notes"], alternatives=[old], camelot=camelot(a["value"]),
                        changed_by="the pack's MIDI notes agree with the name, not with the audio detector")
                r["pitch"]["key"] = key
                r["review"] = [x for x in r.get("review", []) if x["field"] != "key"]
                changed = True
        rel = keys_related(key["value"], mk["value"])
        if changed:
            pass
        elif rel in ("same", "relative"):
            key["confidence"] = round(1 - (1 - key["confidence"]) * (1 - 0.5 * mk["confidence"]), 4)
            key.setdefault("agreeing_sources", None)
            key["agreeing_sources"] = (key["agreeing_sources"] or []) + ["pack MIDI notes"]
        # A single-note line (bass, lead) doesn't pin down a key; only chordal MIDI is a reliable check.
        elif rel is None and mk["confidence"] >= 0.5 and chordal:
            r.setdefault("review", []).append({"field": "key", "reason": f"key: decided {key['value']!r} but the pack's MIDI notes say {mk['value']!r}"})


def rel_win(p: Path, root: Path) -> str:
    return str(p.relative_to(root)).replace("/", "\\")


def _cat_same(a: str, b: str, sample_type: str) -> bool:
    if a == b:
        return True
    if FAMILY.get(a) != FAMILY.get(b):
        return False
    # A generic name ('drums', 'melodic', 'fx') agrees with a specific sound in the same family,
    # except that a drum *loop* is not a single kick/snare.
    if sample_type == "loop" and "drums" in (a, b):
        return False
    return a in GENERIC or b in GENERIC


def _low_heavy(rec: dict) -> bool:
    be = rec.get("timbre", {}).get("band_energy", {}).get("value") or {}
    return (be.get("sub", 0) + be.get("low", 0)) >= 0.5


def decide_category(rec: dict, clap_res: dict | None) -> None:
    """Category from names vs CLAP.

    The pack author's label wins inside the same family (bass vs pluck, percussion vs kick): CLAP's
    zero-shot guess is too coarse to overrule it. Only a confident cross-family conflict (e.g. named
    'bass' but CLAP is sure it is a vocal) goes to the review queue. Bass vs melodic is not flagged
    when the sound is low-frequency heavy, since synth basses often sound like plucks or leads.
    """
    sample_type = rec.get("metadata", {}).get("type", {}).get("value", "unknown")
    nc = rec.pop("_name_category", None)
    name = Candidate(nc[0], nc[1], nc[2]) if nc else None
    clap = None
    if clap_res:
        cat, prob = clap_res["top"][0]
        clap = Candidate(cat, min(0.9, 0.15 + prob * 0.8), "clap:zero-shot")
        rec.setdefault("ml", {})["clap_category_top3"] = F(
            [{"category": c, "probability": round(p, 3)} for c, p in clap_res["top"]], 0.6, "clap:zero-shot")
    meta = rec.setdefault("metadata", {})
    if not name and not clap:
        meta["category"] = F("unknown", 0.0, "none")
        meta["role"] = F("unknown", 0.0, "none")
        return

    flag = None
    if name and clap and not _cat_same(name.value, clap.value, sample_type):
        fam_n, fam_c = FAMILY.get(name.value), FAMILY.get(clap.value)
        if fam_n == fam_c:
            if name.confidence >= 0.6:
                clap = Candidate(clap.value, min(clap.confidence, name.confidence * 0.5), clap.source)
        else:
            prob = clap_res["top"][0][1]
            fams = {fam_n, fam_c}
            # Processed vocal chops/riffs sound like synth leads to CLAP; 808s and synth basses sound like
            # kicks or plucks when they are short. These are not real conflicts.
            near = (fams in ({"vocal", "melodic"}, {"vocal", "fx"})
                    or (fams in ({"bass", "melodic"}, {"bass", "drums"}) and _low_heavy(rec)))
            if name.confidence >= 0.7 and prob >= 0.7 and not near:
                flag = f"category: {name.source} says {name.value!r} but clap:zero-shot is {prob:.0%} sure it is {clap.value!r}"
            elif name.confidence >= 0.6:
                clap = Candidate(clap.value, min(clap.confidence, name.confidence * 0.6), clap.source)
    d = decide("category", [c for c in (name, clap) if c], same=lambda a, b: _cat_same(a, b, sample_type),
               min_conf_to_flag=1.1)
    fld = d.field
    win_vals = {c.value for c in d.candidates if _cat_same(c.value, fld["value"], sample_type)}
    specific = [v for v in win_vals if v not in GENERIC]
    if fld["value"] in GENERIC and specific and not (sample_type == "loop" and fld["value"] == "drums"):
        fld["refined_from"] = fld["value"]
        fld["value"] = specific[0]
    meta["category"] = fld
    meta["role"] = F(FAMILY.get(fld["value"], "unknown"), fld["confidence"], "derived from category",
                     note="drums / bass / melodic / vocal / fx")
    if flag:
        rec.setdefault("review", []).append({"field": "category", "reason": flag})


def apply_clap_tags(rec: dict, clap_res: dict) -> None:
    ml = rec.setdefault("ml", {})
    ml["tags"] = F([{"tag": t, "score": round(z, 2)} for t, z in clap_res["tags"]], 0.4, "clap:zero-shot (z-score vs other tags)")
    mood, z = clap_res["mood"]
    ml["mood"] = F(mood, max(0.15, min(0.6, 0.2 + 0.15 * z)), "clap:zero-shot")


def find_duplicates(recs: list[dict], emb: dict[str, np.ndarray]) -> None:
    by_md5, by_fp = defaultdict(list), defaultdict(list)
    for r in recs:
        if r.get("error"):
            continue
        md5 = r.get("file", {}).get("audio_md5")
        if md5:
            by_md5[md5].append(r)
        fp = r.get("ml", {}).get("chromaprint", {}).get("value")
        if fp:
            by_fp[fp].append(r)
    dup: dict[str, dict[str, str]] = defaultdict(dict)
    for group, how in ((by_md5, "identical audio"), (by_fp, "identical chromaprint")):
        for g in group.values():
            if len(g) > 1:
                for r in g:
                    for o in g:
                        if o is not r:
                            dup[r["id"]].setdefault(o["path"], how)
    ids = [r["id"] for r in recs if r["id"] in emb]
    if len(ids) > 1:
        M = np.stack([emb[i] for i in ids]).astype(np.float32)
        S = M @ M.T
        dur = {r["id"]: r.get("technical", {}).get("duration_s", {}).get("value") for r in recs}
        path = {r["id"]: r["path"] for r in recs}
        ii, jj = np.nonzero(np.triu(S, 1) >= 0.985)
        for a, b in zip(ii, jj):
            ia, ib = ids[a], ids[b]
            da, dbb = dur.get(ia) or 0, dur.get(ib) or 0
            if da and dbb and abs(da - dbb) <= 0.02 * max(da, dbb):
                dup[ia].setdefault(path[ib], f"near-identical sound (CLAP cosine {S[a, b]:.3f})")
                dup[ib].setdefault(path[ia], f"near-identical sound (CLAP cosine {S[a, b]:.3f})")
    for r in recs:
        if r["id"] in dup:
            r.setdefault("ml", {})["duplicates"] = F([{"path": p, "how": h} for p, h in dup[r["id"]].items()], 0.9, "md5 / chromaprint / clap")


def summarize(recs: list[dict]) -> dict:
    ok = [r for r in recs if not r.get("error")]
    def val(r, sec, key):
        return r.get(sec, {}).get(key, {}).get("value")
    s = {
        "file_count": len(recs),
        "errors": len(recs) - len(ok),
        "types": dict(Counter(val(r, "metadata", "type") for r in ok)),
        "categories": dict(Counter(val(r, "metadata", "category") for r in ok).most_common()),
        "roles": dict(Counter(val(r, "metadata", "role") for r in ok)),
        "loop_bpms": dict(Counter(str(val(r, "metadata", "bpm")) for r in ok if val(r, "metadata", "bpm")).most_common()),
        "keys": dict(Counter(val(r, "pitch", "key") for r in ok if val(r, "pitch", "key")).most_common()),
        "total_duration_s": round(sum(val(r, "technical", "duration_s") or 0 for r in ok), 1),
        "review_items": sum(len(r.get("review", [])) for r in recs),
    }
    return s


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


class PackRunner:
    def __init__(self, library_root: Path, workers: int = 16, device: str = "cuda"):
        self.root = library_root
        self.analysis = library_root / ANALYSIS_DIR
        self.workers = workers
        self.device = device
        self._clap = None
        self._pool = None

    def _get_pool(self):
        """One worker pool for the whole run (starting 16 Python processes costs ~15 s, so not per pack)."""
        if self._pool is None:
            # One thread per worker process, so N workers don't each start a full-size BLAS/OpenMP pool.
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                os.environ[var] = "1"
            self._pool = mp.get_context("spawn").Pool(self.workers, maxtasksperchild=500)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    @property
    def clap(self):
        if self._clap is None:
            from .ml.clap import Clap
            log("loading CLAP model")
            self._clap = Clap(self.device)
        return self._clap

    def _rex_inputs(self, f: Path) -> tuple[str | None, dict | None, str | None]:
        """For .rx2: decoded WAV + info written by the Windows tool (SampleIndex rex)."""
        if f.suffix.lower() != ".rx2":
            return None, None, None
        rel = f.relative_to(self.root)
        wav = self.analysis / "rex" / rel.with_suffix(".wav")
        info = self.analysis / "rex" / rel.with_suffix(".json")
        rex = json.loads(info.read_text(encoding="utf-8")) if info.exists() else {}
        if rex.get("error"):
            return None, None, f"RX2 decode failed: {rex['error']}"
        if not wav.exists():
            return None, None, "RX2 not decoded yet: run 'SampleIndex rex' on Windows first"
        return str(wav), rex, None

    def run(self, pack_dir: Path, delete_old_meta: bool = True) -> dict:
        t0 = time.time()
        pack_dir = pack_dir.resolve()
        files = discover(pack_dir)
        log(f"{pack_dir.name}: {len(files)} audio files")
        jobs, recs = [], []
        for f in files:
            rel = rel_win(f, self.root)
            audio, rex, err = self._rex_inputs(f)
            if err:
                recs.append({"id": sample_id(rel), "path": rel, "error": err})
                continue
            jobs.append((str(f), rel, audio, rex))

        clips: list[tuple[dict, np.ndarray]] = []
        emb: dict[str, np.ndarray] = {}
        done = 0
        pool = self._get_pool()
        for rec in pool.imap_unordered(_job, jobs, chunksize=1):
            done += 1
            clip = rec.pop("_clap_clip", None)
            if clip is not None:
                clips.append((rec, clip))
            recs.append(rec)
            if len(clips) >= 48:
                self._clap_batch(clips, emb)
                clips = []
            if done % 200 == 0 or done == len(jobs):
                el = time.time() - t0
                log(f"  {done}/{len(jobs)} files  {done / el:.1f} files/s")
        if clips:
            self._clap_batch(clips, emb)
        for r in recs:
            if not r.get("error") and "metadata" in r and "category" not in r["metadata"]:
                decide_category(r, None)

        find_duplicates(recs, emb)
        midi_links = link_midi(discover(pack_dir, MIDI_EXT), recs, self.root)
        apply_midi_links(recs, midi_links)
        recs.sort(key=lambda r: r["path"].lower())
        review = [{"id": r["id"], "path": r["path"], **item} for r in recs for item in r.get("review", [])]
        for r in recs:
            r.pop("_name_category", None)
            r.pop("_clap_window_s", None)

        pack_rel = rel_win(pack_dir, self.root)
        data = {
            "schema": SCHEMA,
            "generator": f"sample-analyzer {__version__}",
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "pack": pack_dir.name,
            "path": pack_rel,
            "about": ABOUT,
            "stages_completed": [1],
            "models": {"clap": "laion/larger_clap_music_and_speech", "key": "essentia KeyExtractor edma",
                       "tempo": "essentia RhythmExtractor2013 multifeature", "pitch": "essentia PitchYinProbabilistic",
                       "fingerprint": "chromaprint fpcalc"},
            "summary": summarize(recs),
            "review_queue": review,
            "midi_files": midi_links,
            "samples": recs,
        }
        out = pack_dir / NEW_META
        write_json_atomic(out, data)
        self._write_embeddings(pack_dir.name, "clap", recs, emb)
        old = pack_dir / OLD_META
        removed = False
        if delete_old_meta and old.exists():
            old.unlink()
            removed = True
        log(f"{pack_dir.name}: wrote {out.name} ({out.stat().st_size / 1e6:.1f} MB), {len(review)} review items, "
            f"{'deleted old meta.json, ' if removed else ''}{time.time() - t0:.0f}s")
        return data

    def _clap_batch(self, clips: list[tuple[dict, np.ndarray]], emb: dict[str, np.ndarray]) -> None:
        recs = [r for r, _ in clips]
        try:
            e = self.clap.embed([c for _, c in clips])
            res = self.clap.classify(e)
        except Exception as ex:  # noqa: BLE001
            log(f"  CLAP batch failed: {ex}")
            for r in recs:
                decide_category(r, None)
            return
        for r, v, cr in zip(recs, e, res):
            emb[r["id"]] = v.astype(np.float16)
            decide_category(r, cr)
            apply_clap_tags(r, cr)
            r.setdefault("ml", {})["clap_embedding"] = F("stored in _analysis/embeddings", 1.0, "clap:laion/larger_clap_music_and_speech",
                                                         dim=int(v.size), window_start_s=r.pop("_clap_window_s", 0.0), window_s=10.0)

    def _write_embeddings(self, pack: str, model: str, recs: list[dict], emb: dict[str, np.ndarray]) -> None:
        ids = [r["id"] for r in recs if r["id"] in emb]
        if not ids:
            return
        d = self.analysis / "embeddings" / pack
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{model}.npy", np.stack([emb[i] for i in ids]).astype(np.float16))
        write_json_atomic(d / f"{model}.ids.json", {"model": model, "dtype": "float16", "ids": ids})


def _job(args):
    return analyze_file(*args)
