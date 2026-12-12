"""Read embedded metadata chunks without decoding audio.

WAV (RIFF, little endian): fmt, acid (ACID loop info), smpl (sampler: root note, loops), inst,
cue, LIST/INFO, bext.  AIFF (big endian): COMM, INST (base note, loops), MARK, basc (Apple Loops),
NAME/AUTH/ANNO and Apple Loops 'cate' text.
"""

from __future__ import annotations

import struct
from pathlib import Path

from .music import midi_to_name

MAX_CHUNK_READ = 1 << 20  # don't read huge non-audio chunks fully


def _printable(b: bytes) -> str:
    s = b.split(b"\x00")[0].decode("latin-1", errors="replace").strip()
    return "".join(ch for ch in s if ch.isprintable())


def _read_chunks(f, little: bool, end: int):
    fmt = "<4sI" if little else ">4sI"
    while f.tell() + 8 <= end:
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        cid, size = struct.unpack(fmt, hdr)
        start = f.tell()
        yield cid, size, start
        f.seek(start + size + (size & 1))


def parse_wav(path: Path) -> dict:
    out: dict = {}
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            return {"error": "not a RIFF/WAVE file"}
        f.seek(0, 2)
        end = f.tell()
        f.seek(12)
        for cid, size, start in _read_chunks(f, True, end):
            if cid == b"data":
                out["data_bytes"] = size
                continue
            data = f.read(min(size, MAX_CHUNK_READ))
            try:
                if cid == b"fmt ":
                    tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", data[:16])
                    out["fmt"] = {"format_tag": tag, "channels": ch, "sample_rate": sr, "bits": bits}
                elif cid == b"acid":
                    out["acid"] = _acid(data)
                elif cid == b"smpl":
                    out["smpl"] = _smpl(data)
                elif cid == b"inst":
                    out["inst"] = _wav_inst(data)
                elif cid == b"cue ":
                    (n,) = struct.unpack("<I", data[:4])
                    out["cue_points"] = n
                elif cid == b"LIST" and data[:4] == b"INFO":
                    out["info"] = _list_info(data[4:])
                elif cid == b"bext":
                    desc = _printable(data[:256])
                    orig = _printable(data[256:288])
                    out["bext"] = {k: v for k, v in {"description": desc, "originator": orig}.items() if v}
            except struct.error:
                out.setdefault("chunk_errors", []).append(cid.decode("latin-1"))
    return out


def _acid(d: bytes) -> dict:
    flags, root, _u1, _u2, beats, meter_den, meter_num, tempo = struct.unpack("<IHHfIHHf", d[:24])
    res = {
        "flags": flags,
        "one_shot": bool(flags & 0x01),
        "root_note_set": bool(flags & 0x02),
        "stretch": bool(flags & 0x04),
        "disk_based": bool(flags & 0x08),
        "beats": beats,
        "meter": f"{meter_num}/{meter_den}" if meter_den else None,
        "tempo": round(tempo, 3) if tempo and 20 < tempo < 400 else None,
    }
    if flags & 0x02:
        # ACID root note: MIDI number (60 = C4)
        res["root_note_midi"] = root
        res["root_note"] = midi_to_name(root) if 0 <= root < 128 else None
    return res


def _smpl(d: bytes) -> dict:
    (manuf, prod, period, unity, pitch_frac, smpte_fmt, smpte_off, n_loops, sampler_data) = struct.unpack("<9I", d[:36])
    loops = []
    for i in range(min(n_loops, 16)):
        o = 36 + i * 24
        if o + 24 > len(d):
            break
        cue_id, ltype, start, end, frac, count = struct.unpack("<6I", d[o:o + 24])
        loops.append({"type": ltype, "start": start, "end": end, "play_count": count})
    cents = pitch_frac / 4294967296.0 * 100.0
    return {
        "midi_unity_note": unity,
        "unity_note": midi_to_name(unity) if 0 <= unity < 128 else None,
        "pitch_fraction_cents": round(cents, 2),
        "sample_period_ns": period,
        "loops": loops,
    }


def _wav_inst(d: bytes) -> dict:
    note, fine, gain, lo_n, hi_n, lo_v, hi_v = struct.unpack("<BbbBBBB", d[:7])
    return {"unshifted_note": note, "note": midi_to_name(note) if note < 128 else None, "fine_tune_cents": fine,
            "gain_db": gain, "note_range": [lo_n, hi_n]}


def _list_info(d: bytes) -> dict:
    res = {}
    o = 0
    names = {b"INAM": "title", b"ICMT": "comment", b"IGNR": "genre", b"IKEY": "keywords", b"IART": "artist",
             b"ISFT": "software", b"ICOP": "copyright", b"ISBJ": "subject", b"IPRD": "product"}
    while o + 8 <= len(d):
        cid, size = struct.unpack("<4sI", d[o:o + 8])
        val = _printable(d[o + 8:o + 8 + size])
        if cid in names and val:
            res[names[cid]] = val
        o += 8 + size + (size & 1)
    return res


def parse_aiff(path: Path) -> dict:
    out: dict = {}
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"FORM" or head[8:12] not in (b"AIFF", b"AIFC"):
            return {"error": "not an AIFF file"}
        f.seek(0, 2)
        end = f.tell()
        f.seek(12)
        markers: dict[int, int] = {}
        for cid, size, start in _read_chunks(f, False, end):
            if cid == b"SSND":
                out["data_bytes"] = size
                continue
            data = f.read(min(size, MAX_CHUNK_READ))
            try:
                if cid == b"COMM":
                    ch, frames, bits = struct.unpack(">hIh", data[:8])
                    out["comm"] = {"channels": ch, "frames": frames, "bits": bits}
                elif cid == b"INST":
                    base, detune, lo_n, hi_n, lo_v, hi_v, gain = struct.unpack(">bbbbbbh", data[:8])
                    sus = struct.unpack(">hhh", data[8:14])
                    out["inst"] = {"base_note_midi": base, "base_note": midi_to_name(base) if 0 <= base < 128 else None,
                                   "detune_cents": detune, "note_range": [lo_n, hi_n], "gain_db": gain,
                                   "sustain_loop": {"mode": sus[0], "begin_marker": sus[1], "end_marker": sus[2]}}
                elif cid == b"MARK":
                    (n,) = struct.unpack(">H", data[:2])
                    o = 2
                    for _ in range(n):
                        mid, pos = struct.unpack(">hI", data[o:o + 6])
                        ln = data[o + 6]
                        o += 7 + ln + ((ln + 1) & 1)
                        markers[mid] = pos
                    out["markers"] = len(markers)
                elif cid == b"basc":
                    # Apple Loops: version, beats, root note, scale type, time signature
                    ver, beats, root, scale, num, den = struct.unpack(">IIHHHH", data[:16])
                    out["apple_loop"] = {"beats": beats, "root_note_midi": root,
                                         "root_note": midi_to_name(root) if 0 < root < 128 else None,
                                         "scale_type": scale, "meter": f"{num}/{den}" if den else None}
                elif cid in (b"NAME", b"AUTH", b"ANNO", b"(c) "):
                    out.setdefault("text", {})[cid.decode("latin-1").strip()] = _printable(data)
                elif cid == b"cate":
                    words = [w for w in (_printable(p) for p in data.split(b"\x00")) if len(w) > 1]
                    if words:
                        out["apple_loop_categories"] = words[:20]
            except (struct.error, IndexError):
                out.setdefault("chunk_errors", []).append(cid.decode("latin-1"))
        if "inst" in out and markers:
            sl = out["inst"]["sustain_loop"]
            if sl["mode"] and sl["begin_marker"] in markers and sl["end_marker"] in markers:
                sl["start"] = markers[sl["begin_marker"]]
                sl["end"] = markers[sl["end_marker"]]
    return out


def parse_chunks(path: Path) -> dict:
    ext = path.suffix.lower()
    try:
        if ext in (".wav", ".wave"):
            return parse_wav(path)
        if ext in (".aif", ".aiff", ".aifc"):
            return parse_aiff(path)
    except OSError as e:
        return {"error": str(e)}
    return {}
