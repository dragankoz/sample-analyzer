"""The pack's own MIDI files: read basic stats and link each one to its audio loop by name."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

import numpy as np

from .music import NOTE_NAMES, midi_to_name

MIDI_EXT = {".mid", ".midi"}

# Krumhansl-Kessler key profiles (major, minor), index 0 = tonic.
_KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def norm_stem(name: str) -> str:
    s = Path(name).stem.lower()
    s = re.sub(r"(loops?|midi)", "", s)
    return re.sub(r"[^a-z0-9#]", "", s)


def _trailing_number(name: str) -> str | None:
    m = re.search(r"(\d+)\D*$", Path(name).stem)
    return m.group(1).lstrip("0") if m else None


_KEY_TOKEN = re.compile(r"^[A-Ga-g][#b]?(maj|major|min|minor|m)$")


def _signature(name: str) -> tuple[frozenset, frozenset]:
    """Key tokens and numbers in a name: two names that differ in these are different loops."""
    toks = [t for t in re.split(r"[^A-Za-z0-9#]+", Path(name).stem) if t]
    keys = frozenset(t.lower() for t in toks if _KEY_TOKEN.match(t))
    nums = frozenset(t.lstrip("0") for t in toks if t.isdigit())
    return keys, nums


def read_midi(path: Path) -> dict:
    import mido

    mf = mido.MidiFile(str(path))
    tpb = mf.ticks_per_beat or 480
    notes, active = [], {}
    tempo = None
    for track in mf.tracks:
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "set_tempo" and tempo is None:
                tempo = round(mido.tempo2bpm(msg.tempo), 2)
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                st = active.get((msg.channel, msg.note))
                if st:
                    t0, vel = st.pop(0)
                    notes.append((t0 / tpb, (t - t0) / tpb, msg.note, vel, msg.channel))
    out: dict = {"ticks_per_beat": tpb, "tempo_bpm": tempo, "note_count": len(notes)}
    if not notes:
        return out
    pitches = [n[2] for n in notes]
    end = max(n[0] + n[1] for n in notes)
    out.update({
        "length_beats": round(end, 3),
        "lowest": midi_to_name(min(pitches)),
        "highest": midi_to_name(max(pitches)),
        "drum_channel": all(n[4] == 9 for n in notes),
        "max_polyphony": _max_poly(notes),
    })
    if not out["drum_channel"]:
        out["key"] = _ks_key(notes)
    return out


def _max_poly(notes) -> int:
    ev = sorted([(n[0], 1) for n in notes] + [(n[0] + n[1], -1) for n in notes], key=lambda e: (e[0], e[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def _ks_key(notes) -> dict | None:
    hist = np.zeros(12)
    for start, dur, pitch, vel, ch in notes:
        hist[pitch % 12] += max(dur, 0.05)
    if hist.sum() == 0:
        return None
    scores = []
    for tonic in range(12):
        for mode, prof in (("major", _KK_MAJ), ("minor", _KK_MIN)):
            r = np.corrcoef(hist, np.roll(prof, tonic))[0, 1]
            scores.append((r, f"{NOTE_NAMES[tonic]} {mode}"))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    # Confidence from the correlation and the margin to the runner-up (often the relative key).
    conf = max(0.0, min(0.9, best[0])) * min(1.0, 0.5 + 5 * (best[0] - second[0]))
    return {"value": best[1], "confidence": round(conf, 3), "correlation": round(best[0], 3),
            "runner_up": second[1]}


def link_midi(midi_files: list[Path], samples: list[dict], root: Path) -> list[dict]:
    """Return one entry per MIDI file with its stats and the sample id it belongs to (if any)."""
    by_stem: dict[str, list[dict]] = {}
    for s in samples:
        if s.get("error"):
            continue
        by_stem.setdefault(norm_stem(s["filename"]), []).append(s)
    out = []
    for mp in midi_files:
        rel = str(mp.relative_to(root)).replace("/", "\\")
        try:
            info = read_midi(mp)
        except Exception as e:  # noqa: BLE001
            info = {"error": f"{type(e).__name__}: {e}"}
        stem = norm_stem(mp.name)
        match, how, conf = None, None, 0.0
        cands = by_stem.get(stem, [])
        if len(cands) >= 1:
            match, how, conf = cands[0], "same name", 0.95
        else:
            num = _trailing_number(mp.name)
            sig = _signature(mp.name)
            best = (0.0, None)
            for st, ss in by_stem.items():
                if num is None or _trailing_number(ss[0]["filename"]) != num or _signature(ss[0]["filename"]) != sig:
                    continue
                r = difflib.SequenceMatcher(None, stem, st).ratio()
                if r > best[0]:
                    best = (r, ss[0])
            if best[0] >= 0.85:
                match, how, conf = best[1], f"similar name ({best[0]:.2f})", 0.7
        out.append({"path": rel, "sample_id": match["id"] if match else None, "match": how,
                    "match_confidence": conf, **info})
    return out
