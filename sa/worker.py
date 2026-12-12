"""Analyze one sample file on CPU. Runs in a worker process (no torch here).

Returns a record with all CPU-side sections, decisions that don't need the GPU models
(type, BPM, key, root note), review items, and a 48 kHz mono clip for CLAP.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import traceback
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from . import dsp
from .chunks import parse_chunks
from .fields import Candidate, F, decide
from .music import hz_to_midi, keys_related, midi_to_name, norm_pitch_class, pc_index
from .names import FAMILY, parse_names

FX_ONESHOT = {"riser", "downlifter", "impact", "sweep"}
CLAP_SR = 48000
CLAP_MAX_S = 10.0
LOSSY_EXT = {".mp3"}
MAX_ANALYSIS_S = 120.0  # long field recordings: the first 2 minutes (300 s ran WSL out of memory with 16 workers)
GENERIC = {"drums", "melodic", "synth", "fx"}


def sample_id(rel_path: str) -> str:
    return hashlib.sha1(rel_path.lower().encode("utf-8")).hexdigest()[:16]


def collapse_names(cands: list[Candidate], same) -> tuple[Candidate | None, str | None]:
    """Most specific name source wins; agreeing levels raise confidence; conflicts are reported."""
    if not cands:
        return None, None
    cands = sorted(cands, key=lambda c: -c.confidence)
    best = cands[0]
    agree = [c for c in cands[1:] if same(c.value, best.value)]
    conflict = None
    rivals = [c for c in cands[1:] if not same(c.value, best.value) and c.confidence >= 0.74]
    if rivals and best.confidence >= 0.74:
        conflict = f"{best.source} says {best.value!r} but {rivals[0].source} says {rivals[0].value!r}"
    conf = best.confidence
    for c in agree:
        conf = 1 - (1 - conf) * (1 - c.confidence * 0.5)
    src = best.source if not agree else best.source + " (+" + ", ".join(c.source for c in agree[:3]) + ")"
    return Candidate(best.value, min(conf, 0.95), src), conflict


def bpm_same(a: float, b: float) -> bool:
    for r in (1.0, 2.0, 0.5):
        if abs(a - b * r) <= 0.02 * max(a, b * r):
            return True
    return False


def key_same(a: str, b: str) -> bool:
    return keys_related(a, b) in ("same", "relative")


def run_fpcalc(path: Path) -> dict:
    try:
        r = subprocess.run(["fpcalc", "-json", "-length", "120", str(path)], capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            j = json.loads(r.stdout)
            return {"fingerprint": j.get("fingerprint"), "duration": j.get("duration")}
        return {"error": (r.stderr or "").strip()[:200] or f"exit {r.returncode}"}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}


def analyze_file(abs_path: str, rel_path: str, audio_path: str | None = None, rex: dict | None = None) -> dict:
    """abs_path: the original file. audio_path: file to decode (differs for RX2 -> decoded WAV)."""
    try:
        return _analyze(Path(abs_path), rel_path, Path(audio_path) if audio_path else None, rex)
    except Exception as e:  # noqa: BLE001
        return {"id": sample_id(rel_path), "path": rel_path, "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=6)}


def _analyze(path: Path, rel_path: str, audio_path: Path | None, rex: dict | None) -> dict:
    parts = rel_path.replace("\\", "/").split("/")
    rec: dict = {
        "id": sample_id(rel_path),
        "path": rel_path,
        "folder": "\\".join(parts[:-1]),
        "filename": parts[-1],
    }
    review: list[dict] = []
    st = path.stat()
    rec["file"] = {"format": path.suffix.lower().lstrip("."), "size_bytes": st.st_size, "mtime": int(st.st_mtime)}
    if path.suffix.lower() in LOSSY_EXT:
        # Decoded by libsndfile (mpg123). The encoder adds a few ms of padding, and most encoders low-pass
        # around 16-20 kHz, so leading silence, loop-point and bandwidth values reflect the encoding.
        rec["file"]["lossy"] = True

    names = parse_names(parts)
    chunks = parse_chunks(path) if audio_path is None else {}
    if rex:
        chunks["rex"] = rex

    src_audio = audio_path or path
    info = sf.info(str(src_audio))
    sr = info.samplerate
    max_frames = int(MAX_ANALYSIS_S * sr)
    x, sr = sf.read(str(src_audio), dtype="float32", always_2d=True, frames=min(info.frames, max_frames))
    truncated = info.frames > max_frames
    rec["file"]["audio_md5"] = hashlib.md5(x.tobytes()).hexdigest()
    if truncated:
        rec["file"]["analysis_truncated_to_s"] = MAX_ANALYSIS_S
    multichannel = x.shape[1] > 2
    if multichannel:
        # Surround/ambisonic recordings: analyze a mono mix (stereo measures don't apply), and free the
        # multichannel array early; a 96 kHz 4-channel field recording otherwise needs several GB per worker.
        x = x.mean(axis=1, keepdims=True)
    dur = info.frames / sr
    m = x.mean(axis=1)
    m44 = dsp.resample(m, sr, dsp.ESS_SR)

    # ---------------- sections
    tech = dsp.technical(x, sr, info.subtype)
    if truncated:
        tech["duration_s"] = F(dur, 1.0, "file_header", unit="s", frames=info.frames)
    if multichannel:
        tech["channels"] = F(info.channels, 1.0, "file_header", analyzed_as="mono mix of all channels")
    if rex:
        # Decoded by the REX library into a float WAV; report the original file's format.
        if rex.get("bit_depth"):
            tech["bit_depth"] = F(rex["bit_depth"], 1.0, "rex", decoded_as="32f")
        rec["file"]["decoded_from_rx2"] = True
    env, internal = dsp.envelope(m, sr, m44)
    harm, perc_ratio = dsp.hpss(m44)
    env["percussive_ratio"] = F(round(perc_ratio, 3), 0.75, "dsp:median-filter HPSS energy share")
    env["tonal_ratio"] = F(round(1 - perc_ratio, 3), 0.75, "dsp:median-filter HPSS energy share")
    tail_s = (tech["trailing_silence_ms"]["value"] or 0) / 1000
    on = internal.get("onsets")
    last_onset = float(np.max(on)) if on is not None and len(on) else None

    # ---------------- names -> candidates
    name_bpm, bpm_conflict = collapse_names(names.bpm, bpm_same)
    name_key, key_conflict = collapse_names(names.key, lambda a, b: a == b)
    name_note, _ = collapse_names(names.note, lambda a, b: a["pc"] == b["pc"])
    name_type, _ = collapse_names(names.type, lambda a, b: a == b)
    name_cat, _ = collapse_names(names.category, lambda a, b: a == b)
    name_var, _ = collapse_names(names.variant, lambda a, b: a == b)
    for conflict, fld in ((bpm_conflict, "bpm"), (key_conflict, "key")):
        if conflict:
            review.append({"field": fld, "reason": "file and folder names disagree: " + conflict})
    cat_family = FAMILY.get(name_cat.value) if name_cat else None

    acid = chunks.get("acid") or {}
    apple = chunks.get("apple_loop") or {}

    # ---------------- tempo + type
    tempo = None
    looks_loopable = dur >= 1.5 and not (name_type and name_type.value == "one-shot" and name_type.confidence >= 0.7)
    if looks_loopable:
        try:
            tempo = dsp.tempo_estimate(m44)
        except Exception as e:  # noqa: BLE001
            tempo = {"error": str(e)}

    bpm_cands: list[Candidate] = []
    if name_bpm:
        bpm_cands.append(name_bpm)
    if acid.get("tempo") and not acid.get("one_shot"):
        bpm_cands.append(Candidate(acid["tempo"], 0.8 if acid.get("beats") else 0.55, "acid_chunk"))
    if rex and rex.get("tempo"):
        bpm_cands.append(Candidate(rex["tempo"], 0.95, "rex"))
    if tempo and tempo.get("bpm"):
        bpm_cands.append(Candidate(round(tempo["bpm"], 2), 0.25 + 0.5 * tempo["confidence"], "essentia:RhythmExtractor2013"))
    # A bar fit only counts as loop evidence when the BPM came from somewhere other than the length.
    indep_fit, indep_bpm = None, None
    for c in bpm_cands:
        if c.source != "essentia:RhythmExtractor2013":
            indep_fit, indep_bpm = dsp.bar_fit(dur, c.value, _beats_per_bar(acid, apple), tail_s, last_onset), c.value
            break
    if not indep_fit and dur >= 1.5:
        hint = tempo["bpm"] if tempo and tempo.get("bpm") else None
        inferred = dsp.infer_bpm_from_length(dur, hint)
        if inferred:
            b, bars = inferred[0]
            agrees = hint is not None and bpm_same(b, hint)
            bpm_cands.append(Candidate(b, 0.55 if agrees else 0.35, f"length:{bars} bars"))
            if agrees:  # length and audio tempo independently agree
                indep_fit, indep_bpm = dsp.bar_fit(dur, b, 4, tail_s), b
    fx_sound = bool(name_cat and name_cat.value in FX_ONESHOT)

    type_cands: list[Candidate] = []
    if name_type:
        type_cands.append(name_type)
    if acid:
        if acid.get("one_shot"):
            type_cands.append(Candidate("one-shot", 0.75, "acid_chunk"))
        elif acid.get("beats"):
            type_cands.append(Candidate("loop", 0.7, "acid_chunk"))
    if apple.get("beats"):
        type_cands.append(Candidate("loop", 0.7, "apple_loop_chunk"))
    if rex:
        type_cands.append(Candidate("loop", 0.95, "rex"))
    synced = bool(indep_fit and indep_fit.get("fits") and dur >= 1.5 and not indep_fit.get("sub_bar"))
    if synced:
        # Risers/impacts are often cut to whole bars but are still one-shots.
        type_cands.append(Candidate("loop", 0.45 if fx_sound else 0.6, f"length fits {indep_fit['bars']} bars"))
    if fx_sound:
        type_cands.append(Candidate("one-shot", 0.6, f"category: {name_cat.value}"))
    guess = dsp.audio_type_guess(dur, internal, indep_fit)
    if guess:
        type_cands.append(Candidate(guess[0], guess[1], "dsp:envelope"))
    # 0.65: a whole-bar length alone (0.6) is not enough to contradict a one-shot label; one-shots with
    # delay/reverb tails are often cut to whole bars.
    d_type = decide("type", type_cands, min_conf_to_flag=0.65)
    sample_type = d_type.field["value"] if d_type else "one-shot"
    if d_type and d_type.disagreement:
        review.append({"field": "type", "reason": d_type.disagreement})

    meta: dict = {}
    meta["type"] = d_type.field if d_type else F("one-shot", 0.3, "default: no loop evidence")
    if sample_type != "loop" and synced:
        meta["tempo_synced_length"] = F({"bpm": indep_bpm, "bars": indep_fit["bars"]}, 0.5, "dsp:length vs bpm",
                                        note="one-shot whose length is a whole number of bars")
    if name_cat:
        meta["category_from_names"] = F(name_cat.value, name_cat.confidence, name_cat.source)
    if name_var:
        meta["variant"] = F(name_var.value, name_var.confidence, name_var.source)
    if names.genre:
        g, _ = collapse_names(names.genre, lambda a, b: a == b)
        meta["genre_from_names"] = F(g.value, g.confidence, g.source,
                                     all=sorted({c.value for c in names.genre}))
    meta["name_tokens"] = names.tokens
    if chunks:
        meta["chunks"] = {k: v for k, v in chunks.items() if k not in ("fmt", "data_bytes")}

    loop: dict = {}
    if sample_type == "loop":
        d_bpm = decide("bpm", bpm_cands, same=bpm_same, min_conf_to_flag=0.55)
        if d_bpm:
            meta["bpm"] = d_bpm.field
            bpm = float(d_bpm.field["value"])
            fit = dsp.bar_fit(dur, bpm, _beats_per_bar(acid, apple), tail_s, last_onset)
            # Audio tempo trackers often lock to 2/3, 3/4 or 4/3 of the tempo on bass/music loops: when the
            # named BPM gives an exact bar count, the length itself confirms it and nothing is flagged.
            if d_bpm.disagreement and not fit.get("fits"):
                review.append({"field": "bpm", "reason": d_bpm.disagreement})
            if fit.get("fits"):
                meta["bpm"]["confirmed_by"] = f"length = {fit['bars']} bars"
            fit_conf = 0.9 if fit.get("fits") and fit.get("measured_on") != "bars + ringing tail" else 0.7 if fit.get("fits") else 0.5
            loop["bar_count"] = F(fit.get("bars") if fit.get("fits") else fit.get("bars_exact"), fit_conf,
                                  "dsp:length vs bpm", **{k: v for k, v in fit.items() if k != "bars"})
            if not fit.get("fits"):
                review.append({"field": "bar_count",
                               "reason": f"length {dur:.3f}s is {fit.get('bars_exact')} bars at {bpm:g} BPM (expected 1/2/4/8/16)"})
            loop.update(dsp.groove(internal["onsets"], internal["onset_strengths"], bpm, dur))
        if tempo and tempo.get("bpm"):
            loop["audio_tempo"] = F(round(tempo["bpm"], 2), 0.25 + 0.5 * tempo["confidence"], "essentia:RhythmExtractor2013",
                                    beats_s=tempo.get("beats"))
        if rex and rex.get("slices"):
            loop["rex_slices"] = F(rex["slices"], 0.95, "rex")
    elif name_bpm:
        meta["bpm_from_names"] = F(name_bpm.value, name_bpm.confidence * 0.5, name_bpm.source,
                                   note="one-shot: BPM in the name refers to the pack/kit, not this sound")

    # ---------------- key (tonal material only)
    pitch: dict = {}
    is_drum = cat_family == "drums"
    key_cands: list[Candidate] = []
    if name_key:
        key_cands.append(name_key)
    audio_key = None
    # Key only makes sense for loops (or one-shots whose name gives a key, e.g. chord hits).
    if dur >= 1.0 and perc_ratio < 0.8 and not is_drum and (sample_type == "loop" or name_key):
        try:
            audio_key = dsp.key_edma(harm, 1 - perc_ratio)
            if audio_key:
                # A single bass or vocal line rarely states the full scale; key detection on it is weak.
                kc = min(0.9, audio_key["confidence"]) * (0.75 if cat_family in ("bass", "vocal") else 1.0)
                audio_key["confidence"] = kc
                key_cands.append(Candidate(audio_key["value"], kc, "essentia:KeyExtractor(edma, harmonic part)"))
        except Exception as e:  # noqa: BLE001
            pitch["key_error"] = str(e)
    if key_cands and (sample_type == "loop" or name_key):
        d_key = decide("key", key_cands, same=key_same, min_conf_to_flag=0.55)
        if d_key:
            fld = d_key.field
            if name_key and audio_key:
                fld["relation_names_vs_audio"] = keys_related(name_key.value, audio_key["value"]) or "different"
            pitch["key"] = fld
            from .music import camelot
            pitch["key"]["camelot"] = camelot(fld["value"])
            # Parallel / fifth-related answers are normal ambiguity, not errors. Flag only an unrelated key
            # that the audio is confident about.
            if d_key.disagreement and name_key and audio_key:
                rel = keys_related(name_key.value, audio_key["value"])
                if rel is None and audio_key["confidence"] >= 0.7:
                    review.append({"field": "key", "reason": d_key.disagreement})
    elif is_drum and name_key:
        pitch["key"] = F(name_key.value, name_key.confidence * 0.6, name_key.source, note="drum material: key from name only")

    # ---------------- root note (one-shots / tonal)
    f0 = None
    if sample_type != "loop":
        note_cands: list[Candidate] = []
        if name_note:
            note_cands.append(Candidate(name_note.value["pc"], name_note.confidence, name_note.source))
        detail: dict[str, dict] = {}
        is_kick = bool(name_cat and name_cat.value in ("kick", "tom"))
        # Two pitch trackers; keep the more stable one (pYIN can lock onto a chord tone or harmonic).
        # Not for kicks/toms: their pitch glides and the trackers follow the attack.
        best_audio = None
        for fn, label in () if is_kick else ((dsp.pitch_pyin, "essentia:PitchYinProbabilistic"), (dsp.pitch_yinfft, "essentia:PitchYinFFT")):
            try:
                est = fn(m44, internal)
            except Exception:  # noqa: BLE001
                est = None
            if est and est["confidence"] > 0.15 and (best_audio is None or est["confidence"] > best_audio[0]["confidence"]):
                best_audio = (est, label)
        if best_audio:
            est, label = best_audio
            pc = norm_pitch_class(est["note"].rstrip("-0123456789"))
            note_cands.append(Candidate(pc, est["confidence"], label))
            detail[label] = est
            f0 = est["hz"]
        pk_t = float(np.argmax(np.abs(m))) / sr
        if is_kick:
            # The settled body after the pitch drop is what producers tune kicks by.
            body = dsp.low_spectral_pitch(m, sr, pk_t + 0.02, min(dur, pk_t + 0.2), 30, 200 if name_cat.value == "kick" else 400)
            if body:
                pitch["kick_body_pitch" if name_cat.value == "kick" else "body_pitch"] = F(
                    body, body["confidence"], "dsp:low-band spectral peak 20-200 ms after transient")
                bpc = body["note"].rstrip("-0123456789")
                if name_note and _pc_dist(bpc, name_note.value["pc"]) <= 2:
                    # Within the glide range of the labelled note: the label names the pitch class,
                    # the measurement gives octave and how far the body sits from it.
                    lab = name_note.value["pc"]
                    target = min((body["midi"] + d for d in range(-2, 3) if (body["midi"] + d) % 12 == pc_index(lab)),
                                 key=lambda mm: abs(mm - body["midi"]))
                    cents = round((hz_to_midi(body["hz"]) - target) * 100, 1)
                    src = "dsp:kick body (within glide range of the name)"
                    note_cands.append(Candidate(lab, body["confidence"] * 0.9, src))
                    detail[src] = {"midi": target, "note": midi_to_name(target), "cents": cents, "hz": body["hz"]}
                else:
                    note_cands.append(Candidate(bpc, body["confidence"] * 0.9, "dsp:kick body"))
                    detail["dsp:kick body"] = body
                f0 = f0 or body["hz"]
        if cat_family == "bass" and dur > 0.3:
            sus = dsp.low_spectral_pitch(m, sr, pk_t + 0.12, dur, 25, 400)
            if sus:
                pitch["sustain_pitch"] = F(sus, sus["confidence"], "dsp:low-band spectral peak of the sustain (808/bass)")
                note_cands.append(Candidate(sus["note"].rstrip("-0123456789"), sus["confidence"] * 0.9, "dsp:sustain"))
                detail["dsp:sustain"] = sus
                f0 = f0 or sus["hz"]
        smpl = chunks.get("smpl") or {}
        if smpl.get("unity_note"):
            default = smpl["midi_unity_note"] == 60 and not smpl.get("pitch_fraction_cents")
            note_cands.append(Candidate(norm_pitch_class(smpl["unity_note"].rstrip("-0123456789")), 0.2 if default else 0.5, "smpl_chunk"))
        if acid.get("root_note"):
            note_cands.append(Candidate(norm_pitch_class(acid["root_note"].rstrip("-0123456789")), 0.55, "acid_chunk"))
        inst = chunks.get("inst") or {}
        n_inst = inst.get("note") or inst.get("base_note")
        if n_inst:
            default = inst.get("base_note_midi", inst.get("unshifted_note")) == 60
            note_cands.append(Candidate(norm_pitch_class(n_inst.rstrip("-0123456789")), 0.25 if default else 0.5, "inst_chunk"))
        if apple.get("root_note"):
            note_cands.append(Candidate(norm_pitch_class(apple["root_note"].rstrip("-0123456789")), 0.5, "apple_loop_chunk"))
        tonal_enough = (1 - perc_ratio) > 0.3 or (name_cat and name_cat.value in ("kick", "bass"))
        if note_cands and (tonal_enough or name_note):
            d_note = decide("root_note", [c for c in note_cands if c.value], min_conf_to_flag=0.55)
            if d_note:
                pc = d_note.field["value"]
                # Prefer an audio estimate with the same pitch class for octave + cents.
                det = next((detail[c.source] for c in d_note.candidates if c.source in detail and c.value == pc), None)
                value = {"pc": pc, "note": det["note"], "midi": det["midi"], "cents": det["cents"], "hz": det["hz"]} if det else {"pc": pc}
                if not det and name_note and name_note.value.get("octave") is not None:
                    value["note"] = f"{pc}{name_note.value['octave']}"
                fld = d_note.field
                fld["value"] = value
                pitch["root_note"] = fld
                # Kicks and 808s glide; one semitone apart between estimators is not a real conflict.
                far = [c for c in d_note.candidates
                       if c.value != pc and c.confidence >= 0.55 and _pc_dist(c.value, pc) > 1]
                if d_note.disagreement and far:
                    review.append({"field": "root_note", "reason": d_note.disagreement})

    # Loops: attack/decay as the median over hits instead of start-to-loudest-point.
    if sample_type == "loop" and internal.get("per_onset", {}).get("hits", 0) >= 2:
        po = internal["per_onset"]
        src = f"dsp:median over {po['hits']} hits"
        env["attack_ms"] = F(po["attack_ms"], 0.7, src, unit="ms")
        env["decay_ms"] = F(po["decay_ms"], 0.6 if po["decay_ms"] is not None else 0.3, src + " (peak to -20 dB, up to next hit)",
                            unit="ms", hits_without_full_decay=po["hits_without_full_decay"])
        env.pop("tail_ms", None)

    # ---------------- timbre
    timb = dsp.timbre(m, sr, internal, f0, is_loop=sample_type == "loop")

    rec["metadata"] = meta
    rec["technical"] = tech
    rec["envelope"] = env
    if loop:
        rec["loop"] = loop
    rec["pitch"] = pitch
    rec["timbre"] = timb
    fp = run_fpcalc(src_audio)
    rec["ml"] = {"chromaprint": F(fp.get("fingerprint"), 0.9 if fp.get("fingerprint") else 0.0, "chromaprint:fpcalc",
                                  error=fp.get("error"))}
    rec["review"] = review
    # Internal values for the pack step (removed before writing).
    rec["_name_category"] = (name_cat.value, name_cat.confidence, name_cat.source) if name_cat else None
    # CLAP hears at most 10 s: use the loudest 10 s window, so stems that start with silence (construction
    # kits) are judged on their content. Silent clips get no embedding.
    win = int(CLAP_MAX_S * sr)
    start = 0
    if m.size > win:
        hop = max(1, sr // 4)
        fe = np.square(m[: (m.size // hop) * hop].reshape(-1, hop)).sum(axis=1)
        k = win // hop
        cs = np.concatenate(([0.0], np.cumsum(fe)))
        sums = cs[k:] - cs[:-k] if fe.size > k else cs[-1:]
        start = int(np.argmax(sums)) * hop
    seg = m[start:start + win]
    seg_rms_db = dsp.db(float(np.sqrt(np.mean(np.square(seg))))) if seg.size else -150.0
    if seg_rms_db > -60:
        rec["_clap_clip"] = dsp.resample(seg, sr, CLAP_SR).astype(np.float16)
        rec["_clap_window_s"] = round(start / sr, 2)
    return rec


def _pc_dist(a: str, b: str) -> int:
    try:
        ia, ib = pc_index(norm_pitch_class(a)), pc_index(norm_pitch_class(b))
    except (ValueError, TypeError):
        return 12
    d = abs(ia - ib) % 12
    return min(d, 12 - d)


def _beats_per_bar(acid: dict, apple: dict) -> int:
    for meter in (acid.get("meter"), apple.get("meter")):
        if meter and "/" in meter:
            try:
                num = int(meter.split("/")[0])
                if 2 <= num <= 12:
                    return num
            except ValueError:
                pass
    return 4
