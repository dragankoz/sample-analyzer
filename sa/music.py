"""Note and key helpers. Notes use scientific pitch: MIDI 60 = C4 (Ableton calls it C3)."""

from __future__ import annotations

import math

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLAT_TO_SHARP = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#", "CB": "B", "FB": "E", "E#": "F", "B#": "C"}


def norm_pitch_class(name: str) -> str | None:
    """'Bb' -> 'A#', 'c#' -> 'C#'. Returns None if not a note name."""
    if not name:
        return None
    n = name.strip().replace("♯", "#").replace("♭", "b")
    if not n or n[0].upper() not in "ABCDEFG":
        return None
    letter = n[0].upper()
    acc = n[1:2]
    if acc in ("#", "b"):
        key = (letter + acc).upper()
        return _FLAT_TO_SHARP.get(key, letter + "#" if acc == "#" else None)
    return letter


def pc_index(pc: str) -> int:
    return NOTE_NAMES.index(pc)


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def hz_to_note(hz: float) -> dict | None:
    """Frequency -> nearest note with cents offset."""
    if not hz or hz <= 0 or not math.isfinite(hz):
        return None
    m = hz_to_midi(hz)
    n = int(round(m))
    return {"midi": n, "note": midi_to_name(n), "cents": round((m - n) * 100.0, 1), "hz": round(hz, 2)}


def key_name(pc: str, mode: str) -> str:
    return f"{pc} {mode}"


def parse_key_value(v: str) -> tuple[str, str] | None:
    """'A minor' -> ('A', 'minor')."""
    try:
        pc, mode = v.split()
        return pc, mode
    except (ValueError, AttributeError):
        return None


def relative_key(pc: str, mode: str) -> tuple[str, str]:
    i = pc_index(pc)
    if mode == "minor":
        return NOTE_NAMES[(i + 3) % 12], "major"
    return NOTE_NAMES[(i - 3) % 12], "minor"


def keys_same(a: str, b: str) -> bool:
    return a == b


def keys_related(a: str, b: str) -> str | None:
    """Describe how two key names relate ('relative', 'parallel', 'fifth'), or None."""
    pa, pb = parse_key_value(a), parse_key_value(b)
    if not pa or not pb:
        return None
    if pa == pb:
        return "same"
    if relative_key(*pa) == pb:
        return "relative"
    if pa[0] == pb[0]:
        return "parallel"
    d = (pc_index(pa[0]) - pc_index(pb[0])) % 12
    if pa[1] == pb[1] and d in (5, 7):
        return "fifth"
    return None


CAMELOT = {
    ("G#", "minor"): "1A", ("B", "major"): "1B", ("D#", "minor"): "2A", ("F#", "major"): "2B",
    ("A#", "minor"): "3A", ("C#", "major"): "3B", ("F", "minor"): "4A", ("G#", "major"): "4B",
    ("C", "minor"): "5A", ("D#", "major"): "5B", ("G", "minor"): "6A", ("A#", "major"): "6B",
    ("D", "minor"): "7A", ("F", "major"): "7B", ("A", "minor"): "8A", ("C", "major"): "8B",
    ("E", "minor"): "9A", ("G", "major"): "9B", ("B", "minor"): "10A", ("D", "major"): "10B",
    ("F#", "minor"): "11A", ("A", "major"): "11B", ("C#", "minor"): "12A", ("E", "major"): "12B",
}


def camelot(key: str) -> str | None:
    p = parse_key_value(key)
    return CAMELOT.get(p) if p else None
