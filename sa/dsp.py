"""Signal analysis on CPU: technical measurements, envelope, rhythm, pitch/key and timbre.

All functions take float32 audio. `x` is (frames, channels); `m` is the mono mix.
Algorithms that come from Essentia expect 44.1 kHz mono, so callers pass `m44` for those.
"""

from __future__ import annotations

import math

import numpy as np
import pyloudnorm
import soxr
from scipy import ndimage, signal

from .fields import F
from .music import NOTE_NAMES, hz_to_note, norm_pitch_class

SILENCE_DBFS = -60.0
VALID_BARS = (1, 2, 4, 8, 16)
ESS_SR = 44100


def db(x: float, floor: float = -150.0) -> float:
    return 20.0 * math.log10(x) if x > 10 ** (floor / 20) else floor


def resample(m: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return m.astype(np.float32, copy=False)
    return soxr.resample(m, sr, target, quality="HQ").astype(np.float32)


# ---------------------------------------------------------------- technical

def technical(x: np.ndarray, sr: int, subtype: str) -> dict:
    out: dict = {}
    frames, ch = x.shape
    dur = frames / sr
    out["sample_rate"] = F(sr, 1.0, "file_header", unit="Hz")
    out["bit_depth"] = F(_bit_depth(subtype), 1.0, "file_header", encoding=subtype)
    out["channels"] = F(ch, 1.0, "file_header")
    out["duration_s"] = F(dur, 1.0, "file_header", unit="s", frames=frames)

    absx = np.abs(x)
    peak = float(absx.max()) if frames else 0.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if frames else 0.0
    out["sample_peak_dbfs"] = F(db(peak), 1.0, "dsp", unit="dBFS")
    out["rms_dbfs"] = F(db(rms), 1.0, "dsp", unit="dBFS")
    out["crest_factor_db"] = F(db(peak) - db(rms) if rms > 0 else None, 1.0, "dsp", unit="dB")

    # True peak: 4x oversampling (ITU-R BS.1770 style).
    try:
        seg = x if frames <= sr * 120 else x[: sr * 120]
        tp = max(float(np.abs(signal.resample_poly(seg[:, c], 4, 1)).max()) for c in range(ch))
        out["true_peak_dbtp"] = F(db(tp), 0.98, "dsp:4x-oversampling", unit="dBTP")
    except Exception as e:  # noqa: BLE001
        out["true_peak_dbtp"] = F(None, 0.0, "dsp:4x-oversampling", error=str(e))

    # Loudness (EBU R128). Integrated loudness needs >= 400 ms; shorter files use one block.
    try:
        xx = x if ch <= 5 else x[:, :2]
        if dur >= 0.4:
            lufs = pyloudnorm.Meter(sr).integrated_loudness(xx)
            out["lufs"] = F(lufs if np.isfinite(lufs) else None, 0.98, "dsp:pyloudnorm-bs1770", unit="LUFS")
        elif dur > 0.02:
            lufs = pyloudnorm.Meter(sr, block_size=dur * 0.999).integrated_loudness(xx)
            out["lufs"] = F(lufs if np.isfinite(lufs) else None, 0.6, "dsp:pyloudnorm-single-block",
                            unit="LUFS", note="file shorter than 400 ms: K-weighted loudness of the whole file")
    except Exception as e:  # noqa: BLE001
        out["lufs"] = F(None, 0.0, "dsp:pyloudnorm", error=str(e))

    # Leading / trailing silence
    thr = 10 ** (SILENCE_DBFS / 20)
    loud = np.nonzero(absx.max(axis=1) > thr)[0]
    if loud.size:
        lead, trail = loud[0] / sr, (frames - 1 - loud[-1]) / sr
    else:
        lead, trail = dur, 0.0
    out["leading_silence_ms"] = F(lead * 1000, 1.0, f"dsp:threshold {SILENCE_DBFS:g} dBFS", unit="ms")
    out["trailing_silence_ms"] = F(trail * 1000, 1.0, f"dsp:threshold {SILENCE_DBFS:g} dBFS", unit="ms")

    # Clipping: runs of >= 3 samples at full scale, or any sample above full scale (float files).
    clip_level = 0.9999
    runs = 0
    clipped = 0
    for c in range(ch):
        hot = absx[:, c] >= clip_level
        clipped += int(hot.sum())
        if hot.any():
            d = np.diff(np.concatenate(([0], hot.view(np.int8), [0])))
            starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
            runs += int(np.sum((ends - starts) >= 3))
    over = int((absx > 1.0).sum())
    out["clipping"] = F(runs > 0 or over > 0, 0.9, "dsp:full-scale runs >= 3 samples",
                        clipped_runs=runs, samples_at_full_scale=clipped, samples_over_full_scale=over)

    m = x.mean(axis=1)
    out["dc_offset"] = F(float(m.mean()) if frames else 0.0, 1.0, "dsp")

    # Stereo
    if ch >= 2 and frames:
        L, R = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
        dual_mono = bool(np.max(np.abs(L - R)) < 1e-4)
        mid, side = (L + R) / 2, (L - R) / 2
        rl, rr = np.sqrt(np.mean(L * L)), np.sqrt(np.mean(R * R))
        rm, rs = np.sqrt(np.mean(mid * mid)), np.sqrt(np.mean(side * side))
        corr = float(np.sum(L * R) / math.sqrt(np.sum(L * L) * np.sum(R * R))) if rl > 0 and rr > 0 else 1.0
        width = float(rs / rm) if rm > 0 else (float("inf") if rs > 0 else 0.0)
        loss = db(rm) - db(math.sqrt((rl * rl + rr * rr) / 2)) if rl + rr > 0 else 0.0
        rating = "good" if corr > 0.5 and loss > -1.5 else ("fair" if corr > 0.0 and loss > -3.0 else "poor")
        out["stereo"] = F(not dual_mono, 1.0, "dsp", dual_mono=dual_mono)
        out["stereo_correlation"] = F(corr, 1.0, "dsp:pearson L/R")
        out["stereo_width"] = F(min(width, 10.0), 1.0, "dsp:side/mid rms ratio", note="0 = mono, 1 = as much side as mid")
        out["mono_compatibility"] = F(rating, 0.85, "dsp:correlation + mono-sum loss", mono_sum_change_db=loss)
    else:
        out["stereo"] = F(False, 1.0, "file_header", dual_mono=False)

    # Bandwidth cutoff (detects lowpassed / MP3-sourced material)
    out.update(bandwidth(m, sr))

    # Loop-point click: jump between last and first sample vs. local slope.
    if frames > 512:
        jump = float(np.max(np.abs(x[-1] - x[0])))
        slope = max(float(np.sqrt(np.mean(np.square(np.diff(x[-256:], axis=0))))),
                    float(np.sqrt(np.mean(np.square(np.diff(x[:256], axis=0))))), 1e-7)
        ratio = jump / slope
        click = jump > 0.02 and ratio > 4.0
        out["loop_point_click"] = F(click, 0.75, "dsp:boundary discontinuity",
                                    jump_dbfs=db(jump), jump_vs_local_slope=min(ratio, 1e4),
                                    start_level_dbfs=db(float(np.max(np.abs(x[0])))),
                                    end_level_dbfs=db(float(np.max(np.abs(x[-1])))))
    return out


def _bit_depth(subtype: str) -> int | str | None:
    return {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": "32f", "DOUBLE": "64f",
            "ALAW": 8, "ULAW": 8, "IMA_ADPCM": 4, "MS_ADPCM": 4,
            # Lossy: decoded to float, no fixed bit depth.
            "MPEG_LAYER_I": "lossy", "MPEG_LAYER_II": "lossy", "MPEG_LAYER_III": "lossy"}.get(subtype, subtype)


def bandwidth(m: np.ndarray, sr: int) -> dict:
    if m.size < 2048:
        return {}
    f, p = signal.welch(m, sr, nperseg=4096 if m.size >= 4096 else 2048)
    pdb = 10 * np.log10(p + 1e-20)
    sm = ndimage.uniform_filter1d(pdb, 5)
    band = (f >= 100) & (f <= 8000)
    if not band.any():
        return {}
    ref = float(np.percentile(sm[band], 95))
    above = np.nonzero(sm > ref - 70)[0]
    if not above.size:
        return {}
    cut_i = int(above[-1])
    cutoff = float(f[cut_i])
    nyq = sr / 2
    # Brickwall: a steep drop right above the cutoff, well below Nyquist.
    j = np.searchsorted(f, cutoff + 1000)
    drop = float(sm[cut_i - 2] - sm[min(j, len(sm) - 1)]) if cut_i >= 2 else 0.0
    lowpassed = cutoff < 0.9 * nyq and drop > 25
    return {"bandwidth_cutoff_hz": F(cutoff, 0.75 if lowpassed else 0.6, "dsp:welch -70 dB from band level",
                                     unit="Hz", lowpassed=lowpassed, drop_db_per_khz=drop)}


# ---------------------------------------------------------------- envelope

def envelope(m: np.ndarray, sr: int, m44: np.ndarray) -> tuple[dict, dict]:
    """Returns (fields, internal) where internal carries onsets/envelope for other analyses."""
    out: dict = {}
    hop = max(1, int(sr * 0.005))
    n = m.size // hop
    internal: dict = {"onsets": np.array([]), "onset_strengths": np.array([])}
    if n < 4:
        return out, internal
    fr = m[: n * hop].reshape(n, hop)
    env = np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1))
    env_db = 20 * np.log10(env + 1e-9)
    t = lambda i: i * hop / sr * 1000  # noqa: E731
    pk = int(np.argmax(env_db))
    pk_db = float(env_db[pk])
    onset_i = int(np.argmax(env_db > pk_db - 40))
    att_end = int(np.argmax(env_db[onset_i:] >= pk_db - 1)) + onset_i
    out["attack_ms"] = F(t(att_end - onset_i), 0.85, "dsp:rms envelope 5 ms, -40 dB to -1 dB of peak", unit="ms")
    after = env_db[pk:]
    dec = np.nonzero(after < pk_db - 20)[0]
    if dec.size:
        d_i = pk + int(dec[0])
        out["decay_ms"] = F(t(d_i - pk), 0.8, "dsp:peak to -20 dB", unit="ms")
        tail_region = np.nonzero(env_db[d_i:] > max(pk_db - 60, -90))[0]
        tail_end = d_i + int(tail_region[-1]) if tail_region.size else d_i
        out["tail_ms"] = F(t(tail_end - d_i), 0.75, "dsp:-20 dB to -60 dB of peak", unit="ms")
    else:
        out["decay_ms"] = F(None, 0.8, "dsp:peak to -20 dB", note="never drops 20 dB below peak (sustained)")
    active = env_db > pk_db - 40
    if active.any():
        a0, a1 = np.nonzero(active)[0][[0, -1]]
        mid = env_db[a0 + (a1 - a0) // 4: a0 + 3 * (a1 - a0) // 4 + 1]
        out["sustain_level_db"] = F(float(np.median(mid)) - pk_db if mid.size else None, 0.7,
                                    "dsp:median of middle half vs peak", unit="dB")
    end_n = max(1, int(0.05 * sr / hop))
    internal["end_level_db"] = float(np.max(env_db[-end_n:])) - pk_db
    internal["start_level_db"] = float(np.max(env_db[:end_n])) - pk_db
    internal["env_db"] = env_db
    internal["hop_s"] = hop / sr

    # Onsets (Essentia OnsetRate expects 44.1 kHz)
    try:
        import essentia.standard as es

        if m44.size >= 4096:
            onsets, rate = es.OnsetRate()(m44)
            onsets = np.asarray(onsets, dtype=np.float64)
        else:
            onsets, rate = np.array([0.0]), 0.0
        # Strength: envelope rise around each onset
        strengths = []
        for o in onsets:
            i = int(o / internal["hop_s"])
            lo, hi = max(0, i - 2), min(n, i + 6)
            pre = env[max(0, i - 4): max(1, i)].min() if i > 0 else 0.0
            strengths.append(float(env[lo:hi].max() - pre) if hi > lo else 0.0)
        s = np.asarray(strengths)
        if s.size and s.max() > 0:
            s = s / s.max()
        internal["onsets"], internal["onset_strengths"] = onsets, s
        internal["per_onset"] = _per_onset_envelope(env_db, onsets, internal["hop_s"])
        out["onset_count"] = F(int(onsets.size), 0.8, "essentia:OnsetRate")
        out["onset_rate_per_s"] = F(float(rate), 0.8, "essentia:OnsetRate")
        out["onsets_s"] = F([round(float(v), 4) for v in onsets[:256]], 0.8, "essentia:OnsetRate",
                            truncated=onsets.size > 256 or None)
    except Exception as e:  # noqa: BLE001
        out["onset_count"] = F(None, 0.0, "essentia:OnsetRate", error=str(e))
    return out, internal


def _per_onset_envelope(env_db: np.ndarray, onsets: np.ndarray, hop_s: float) -> dict:
    """Median attack and decay over the hits of a loop (each hit measured up to the next one)."""
    n = env_db.size
    idx = sorted({int(o / hop_s) for o in onsets if 0 <= int(o / hop_s) < n})
    attacks, decays, censored = [], [], 0
    for k, oi in enumerate(idx):
        nxt = idx[k + 1] if k + 1 < len(idx) else n
        win_end = min(nxt, oi + int(0.1 / hop_s) + 1)
        if win_end <= oi:
            continue
        pi = oi + int(np.argmax(env_db[oi:win_end]))
        start = max(0, oi - 2)
        floor = env_db[pi] - 40
        while start > 0 and env_db[start - 1] > floor and env_db[start - 1] < env_db[start]:
            start -= 1
        attacks.append((pi - start) * hop_s * 1000)
        seg = env_db[pi:nxt]
        below = np.nonzero(seg < env_db[pi] - 20)[0]
        if below.size:
            decays.append(below[0] * hop_s * 1000)
        else:
            censored += 1
    return {
        "attack_ms": float(np.median(attacks)) if attacks else None,
        "decay_ms": float(np.median(decays)) if decays else None,
        "hits": len(idx),
        "hits_without_full_decay": censored,
    }


def hpss(m44: np.ndarray, max_s: float = 30.0) -> tuple[np.ndarray, float]:
    """Median-filter harmonic/percussive separation. Returns (harmonic signal, percussive energy ratio).

    Hop 1024 (23 ms) with a 9-frame time median (~0.2 s) and a 17-bin frequency median: about a third
    of the cost of hop 512 / 17 frames, with the same result for key detection and the tonal ratio.
    """
    y = m44[: int(ESS_SR * max_s)]
    if y.size < 4096:
        return y, 0.5
    f, t, Z = signal.stft(y, ESS_SR, nperseg=2048, noverlap=1024)
    S = np.abs(Z).astype(np.float32)
    H = ndimage.median_filter(S, size=(1, 9), mode="nearest")
    P = ndimage.median_filter(S, size=(17, 1), mode="nearest")
    H2, P2 = H * H, P * P
    mask_h = H2 / (H2 + P2 + 1e-12)
    eh = float(np.sum((mask_h * S) ** 2))
    ep = float(np.sum(((1 - mask_h) * S) ** 2))
    _, harm = signal.istft(Z * mask_h, ESS_SR, nperseg=2048, noverlap=1024)
    ratio = ep / (eh + ep) if eh + ep > 0 else 0.5
    return harm[: y.size].astype(np.float32), ratio


def audio_type_guess(dur: float, internal: dict, bpm_fit: dict | None) -> tuple[str, float] | None:
    """One-shot vs loop from the sound itself."""
    end_db = internal.get("end_level_db")
    if end_db is None:
        return None
    onsets = internal.get("onsets", np.array([]))
    n_on = int(onsets.size)
    score = 0.0  # >0 loop, <0 one-shot
    if end_db < -40:
        score -= 1.0
    elif end_db > -20:
        score += 0.7
    if bpm_fit and bpm_fit.get("fits"):
        score += 1.0
    if n_on <= 2 and dur < 3:
        score -= 0.8
    elif n_on >= 4:
        score += 0.5
    if dur < 1.0:
        score -= 0.7
    if abs(score) < 0.5:
        return None
    return ("loop", min(0.75, 0.45 + 0.1 * score)) if score > 0 else ("one-shot", min(0.75, 0.45 - 0.1 * score))


# ---------------------------------------------------------------- rhythm

def tempo_estimate(m44: np.ndarray) -> dict | None:
    import essentia.standard as es

    if m44.size < ESS_SR * 1.5:
        return None
    y = m44[: ESS_SR * 60]
    bpm, ticks, conf, estimates, _ = es.RhythmExtractor2013(method="multifeature")(y)
    return {"bpm": float(bpm), "confidence": float(min(1.0, conf / 5.32)), "beats": [round(float(b), 4) for b in ticks[:128]]}


SUB_BARS = (0.5,)  # half-bar (2-beat) loops: common for percussion/hat loops


def bar_fit(dur: float, bpm: float, beats_per_bar: int = 4, tail_s: float = 0.0,
            last_onset_s: float | None = None) -> dict:
    """Does the length match a whole number of bars (1/2/4/8/16, or exactly half a bar) at this BPM?

    Also accepts N bars followed by a ringing tail when every hit falls inside the first N bars.
    """
    bar_s = beats_per_bar * 60.0 / bpm
    res = None
    for length, label in ((dur, "full length"), (dur - tail_s, "without trailing silence")):
        if length <= 0:
            continue
        bars = length / bar_s
        nearest = min(VALID_BARS + SUB_BARS, key=lambda b: abs(b - bars))
        err_ms = abs(length - nearest * bar_s) * 1000
        tol_ms = max(15.0, 0.005 * length * 1000)
        cand = {"bars_exact": round(bars, 3), "bars": nearest, "error_ms": round(err_ms, 1), "fits": err_ms <= tol_ms,
                "measured_on": label}
        if res is None or (cand["fits"] and not res["fits"]) or (cand["fits"] == res["fits"] and err_ms < res["error_ms"]):
            res = cand
    if res and not res["fits"]:
        # Any exact whole number of bars (e.g. 9 = 8 bars + a pickup) still confirms the BPM; the count is
        # just unusual. Marked non-standard instead of failing.
        for length, label in ((dur, "full length"), (dur - tail_s, "without trailing silence")):
            n = round(length / bar_s)
            if 1 <= n <= 64 and abs(length - n * bar_s) * 1000 <= max(15.0, 0.005 * length * 1000):
                res = {"bars_exact": round(length / bar_s, 3), "bars": n, "error_ms": round(abs(length - n * bar_s) * 1000, 1),
                       "fits": True, "measured_on": label, "nonstandard_count": True}
                break
    if res and not res["fits"] and last_onset_s is not None:
        for n in VALID_BARS:
            body = n * bar_s
            if body > dur + 0.015:
                break
            if body >= last_onset_s + 0.03:
                tail = dur - body
                if tail <= max(0.5 * body, 2.5):
                    res = {"bars_exact": res["bars_exact"], "bars": n, "error_ms": 0.0, "fits": True,
                           "measured_on": "bars + ringing tail", "tail_s": round(tail, 3)}
                break
    if res:
        res["sub_bar"] = res.get("bars", 1) < 1
    return res or {"fits": False}


def infer_bpm_from_length(dur: float, hint: float | None) -> list[tuple[float, int]]:
    """BPMs (70-180) that make the length a whole number of bars."""
    out = []
    for bars in VALID_BARS:
        b = bars * 4 * 60.0 / dur
        if 70 <= b <= 180:
            out.append((round(b, 2), bars))
    if hint:
        out.sort(key=lambda bb: min(abs(bb[0] - hint), abs(bb[0] - 2 * hint), abs(bb[0] - hint / 2)))
    return out


def groove(onsets: np.ndarray, strengths: np.ndarray, bpm: float, dur: float) -> dict:
    """16-step groove template (timing offset + accent per 16th, folded over bars) and swing."""
    if onsets.size < 4 or not bpm:
        return {}
    step = 60.0 / bpm / 4
    k = np.round(onsets / step).astype(int)
    off = (onsets - k * step) * 1000.0
    pos = k % 16
    tmpl = []
    for p in range(16):
        sel = pos == p
        tmpl.append({
            "step": p + 1,
            "hits": int(sel.sum()),
            "offset_ms": round(float(np.mean(off[sel])), 1) if sel.any() else None,
            "accent": round(float(np.mean(strengths[sel])), 3) if sel.any() and strengths.size else None,
        })
    odd = (pos % 2) == 1
    out = {"groove_template": F(tmpl, min(0.8, 0.3 + 0.02 * onsets.size), "dsp:onsets folded onto 16th grid",
                                note="offset_ms > 0 means late (laid back); accent is relative strength 0..1")}
    if odd.sum() >= 3:
        o = off[odd]
        swing = 50.0 + 50.0 * float(np.median(o)) / (step * 1000.0)
        spread = float(np.std(o)) / (step * 1000.0)
        conf = max(0.2, min(0.85, 0.3 + 0.03 * odd.sum() - spread))
        out["swing_percent"] = F(round(swing, 1), conf, "dsp:median delay of off-beat 16ths",
                                 note="50 = straight, ~66 = triplet feel (MPC-style)")
    else:
        out["swing_percent"] = F(None, 0.2, "dsp:median delay of off-beat 16ths", note="too few off-beat onsets")
    return out


# ---------------------------------------------------------------- pitch / key

def key_edma(harm44: np.ndarray, tonal_ratio: float) -> dict:
    import essentia.standard as es

    if harm44.size < ESS_SR:
        return {}
    k, scale, strength = es.KeyExtractor(profileType="edma", sampleRate=ESS_SR)(harm44)
    pc = norm_pitch_class(k)
    conf = float(strength) * (0.6 + 0.4 * min(1.0, tonal_ratio / 0.6))
    return {"value": f"{pc} {scale}", "confidence": conf, "strength": float(strength)}


def pitch_pyin(m44: np.ndarray, internal: dict) -> dict | None:
    """Root note for tonal one-shots: probabilistic YIN over the sustained part."""
    import essentia.standard as es

    if m44.size < 4096:
        return None
    pitch, prob = es.PitchYinProbabilistic(frameSize=2048, hopSize=256, sampleRate=ESS_SR, outputUnvoiced="zero")(m44)
    pitch, prob = np.asarray(pitch), np.asarray(prob)
    hop_s = 256 / ESS_SR
    start = int(0.03 / hop_s)
    env_db, ehop = internal.get("env_db"), internal.get("hop_s")
    stop = pitch.size
    if env_db is not None:
        pk = int(np.argmax(env_db))
        below = np.nonzero(env_db[pk:] < env_db[pk] - 30)[0]
        if below.size:
            stop = min(stop, int((pk + below[0]) * ehop / hop_s))
        start = max(start, int(pk * ehop / hop_s) + int(0.02 / hop_s))
    seg_p, seg_v = pitch[start:stop], prob[start:stop]
    voiced = (seg_p > 0) & (seg_v > 0.5)
    if voiced.sum() < 5:
        return None
    hz = float(np.median(seg_p[voiced]))
    cents = 1200 * np.log2(seg_p[voiced] / hz)
    stability = float(np.std(cents))
    conf = float(np.mean(seg_v[voiced])) * float(voiced.mean()) * max(0.0, 1 - stability / 150)
    note = hz_to_note(hz)
    if not note:
        return None
    return {**note, "confidence": min(0.95, conf), "stability_cents": round(stability, 1), "voiced_fraction": round(float(voiced.mean()), 3)}


def pitch_yinfft(m44: np.ndarray, internal: dict) -> dict | None:
    """Second pitch estimator: YIN in the frequency domain, framewise, over the sustained part."""
    import essentia.standard as es

    if m44.size < 4096:
        return None
    hop = 1024
    yin, win, spec = es.PitchYinFFT(frameSize=4096, sampleRate=ESS_SR), es.Windowing(type="hann"), es.Spectrum()
    res = [yin(spec(win(fr))) for fr in es.FrameGenerator(m44, frameSize=4096, hopSize=hop, startFromZero=True)]
    if not res:
        return None
    hz = np.array([r[0] for r in res])
    cf = np.array([r[1] for r in res])
    env_db, ehop = internal.get("env_db"), internal.get("hop_s")
    start, stop = 0, hz.size
    if env_db is not None:
        pk = int(np.argmax(env_db))
        start = int((pk * ehop + 0.02) * ESS_SR / hop)
        below = np.nonzero(env_db[pk:] < env_db[pk] - 30)[0]
        if below.size:
            stop = max(start + 1, int((pk + below[0]) * ehop * ESS_SR / hop))
    hz, cf = hz[start:stop], cf[start:stop]
    good = (cf > 0.7) & (hz > 25)
    if good.sum() < 3:
        return None
    f0 = float(np.median(hz[good]))
    cents = 1200 * np.log2(hz[good] / f0)
    stability = float(np.std(cents))
    conf = float(np.mean(cf[good])) * float(good.mean()) * max(0.0, 1 - stability / 150)
    note = hz_to_note(f0)
    if not note:
        return None
    return {**note, "confidence": min(0.95, conf), "stability_cents": round(stability, 1), "voiced_fraction": round(float(good.mean()), 3)}


def low_spectral_pitch(m: np.ndarray, sr: int, t0: float, t1: float, fmin: float, fmax: float) -> dict | None:
    """Dominant low frequency in a time window (kick body, 808 sustain)."""
    a, b = int(t0 * sr), int(min(t1, m.size / sr) * sr)
    seg = m[a:b]
    if seg.size < int(0.03 * sr):
        return None
    seg = seg * np.hanning(seg.size)
    nfft = 1 << max(16, int(math.ceil(math.log2(seg.size))))
    spec = np.abs(np.fft.rfft(seg, nfft))
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        return None
    idx = np.nonzero(band)[0]
    i = int(idx[np.argmax(spec[idx])])
    if 0 < i < spec.size - 1:  # parabolic interpolation
        y0, y1, y2 = np.log(spec[i - 1:i + 2] + 1e-12)
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
        hz = float(freqs[i] + d * (freqs[1] - freqs[0]))
    else:
        hz = float(freqs[i])
    total = float(spec[band].sum()) + 1e-12
    prom = float(spec[i]) / (float(np.median(spec[band])) + 1e-12)
    share = float(spec[max(0, i - 3): i + 4].sum()) / total
    note = hz_to_note(hz)
    if not note:
        return None
    conf = max(0.1, min(0.9, 0.25 + 0.5 * share + 0.02 * min(prom, 10)))
    return {**note, "confidence": conf}


# ---------------------------------------------------------------- timbre

BANDS = [("sub", 20, 60), ("low", 60, 250), ("low_mid", 250, 500), ("mid", 500, 2000), ("presence", 2000, 6000), ("air", 6000, 20000)]


def timbre(m: np.ndarray, sr: int, internal: dict, f0: float | None, is_loop: bool = False) -> dict:
    out: dict = {}
    if m.size < 2048:
        return out
    f, t, Z = signal.stft(m[: sr * 60], sr, nperseg=2048, noverlap=1024)
    S = np.abs(Z) + 1e-12
    P = S * S
    w = P.sum(axis=0)
    w = w / (w.sum() + 1e-30)  # frames weighted by energy, so silence doesn't count
    flat = np.exp(np.mean(np.log(P), axis=0)) / np.mean(P, axis=0)
    flatness = float(np.sum(w * flat))
    cum = np.cumsum(P, axis=0) / P.sum(axis=0)
    rolloff = float(np.sum(w * f[np.argmax(cum >= 0.85, axis=0)]))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(m[: sr * 60]).astype(np.int8))))) * sr / 2

    fw, p = signal.welch(m, sr, nperseg=4096 if m.size >= 4096 else 2048)
    audible = (fw >= 20) & (fw <= 20000)
    centroid = float(np.sum(fw[audible] * p[audible]) / (np.sum(p[audible]) + 1e-30))
    lo, hi = math.log10(100), math.log10(8000)
    bright01 = max(0.0, min(1.0, (math.log10(max(centroid, 1)) - lo) / (hi - lo)))
    out["brightness"] = F(round(bright01, 3), 0.9, "dsp:power spectral centroid (log 100 Hz..8 kHz -> 0..1)", centroid_hz=centroid)
    out["noisiness"] = F(round(flatness, 3), 0.85, "dsp:spectral flatness (0 tonal .. 1 noise)")
    out["rolloff_85_hz"] = F(rolloff, 0.9, "dsp:85% energy rolloff", unit="Hz")
    out["zero_crossing_rate_hz"] = F(zcr, 0.95, "dsp", unit="Hz")

    tot = float(p[(fw >= 20) & (fw <= 20000)].sum()) + 1e-20
    bands = {}
    for name, lo, hi in BANDS:
        sel = (fw >= lo) & (fw < min(hi, sr / 2))
        e = float(p[sel].sum()) / tot if sel.any() else 0.0
        bands[name] = round(e, 4)
    out["band_energy"] = F(bands, 0.9, "dsp:welch, share of 20 Hz-20 kHz energy",
                           bands_hz={n: [lo, hi] for n, lo, hi in BANDS})

    # Reverb estimate: Schroeder energy decay after the loudest point / last hit.
    rv = _reverb(m, sr, internal)
    if is_loop and rv.get("value") is not None:
        rv["confidence"] = 0.2
        rv["note"] = "loop: measured on the decay after the last hit only; low confidence"
    out["reverb"] = rv
    out["saturation"] = _saturation(m, sr, f0)
    return out


def _reverb(m: np.ndarray, sr: int, internal: dict) -> dict:
    onsets = internal.get("onsets", np.array([]))
    start = int(np.argmax(np.abs(m)))
    if onsets.size:
        last = int(onsets[-1] * sr)
        if (m.size - last) / sr > 0.3:
            start = max(start, last)
    tail = m[start:].astype(np.float64)
    if tail.size < int(0.15 * sr):
        return F(None, 0.15, "heuristic:schroeder decay", note="tail too short to estimate")
    edc = np.cumsum((tail ** 2)[::-1])[::-1]
    edc_db = 10 * np.log10(edc / (edc[0] + 1e-20) + 1e-20)
    tt = np.arange(edc_db.size) / sr

    def fit(a: float, b: float):
        sel = (edc_db <= a) & (edc_db >= b)
        if sel.sum() < 10:
            return None
        slope = np.polyfit(tt[sel], edc_db[sel], 1)[0]
        return -60.0 / slope if slope < 0 else None

    rt = fit(-5, -25)
    method = "T20"
    if rt is None:
        rt, method = fit(-5, -15), "T10"
    if rt is None:
        return F(None, 0.15, "heuristic:schroeder decay", note="decay not measurable")
    label = "dry" if rt < 0.3 else "room" if rt < 1.0 else "hall" if rt < 2.5 else "large/long tail"
    return F(label, 0.35, f"heuristic:schroeder decay ({method})", rt60_s=round(rt, 2),
             note="estimate of the decay after the last hit; long synth releases also read as reverb")


def _saturation(m: np.ndarray, sr: int, f0: float | None) -> dict:
    peak = float(np.max(np.abs(m))) + 1e-12
    near_peak = float(np.mean(np.abs(m) > peak * 0.89))  # within 1 dB of peak
    rms = float(np.sqrt(np.mean(m.astype(np.float64) ** 2))) + 1e-12
    crest = 20 * math.log10(peak / rms)
    thd = None
    if f0 and 30 < f0 < 2000 and m.size > sr * 0.2:
        seg = m[int(0.05 * sr): int(0.05 * sr) + min(m.size, sr)]
        seg = seg * np.hanning(seg.size)
        nfft = 1 << 17
        sp = np.abs(np.fft.rfft(seg, nfft))
        fr = np.fft.rfftfreq(nfft, 1 / sr)

        def amp(h):
            fh = f0 * h
            if fh > sr / 2 * 0.95:
                return 0.0
            sel = np.abs(fr - fh) < max(3.0, f0 * 0.03)
            return float(sp[sel].max()) if sel.any() else 0.0

        a1 = amp(1)
        if a1 > 0:
            thd = math.sqrt(sum(amp(h) ** 2 for h in range(2, 11))) / a1
    score = 0.0
    score += min(1.0, near_peak * 20) * 0.4
    score += max(0.0, min(1.0, (12 - crest) / 9)) * 0.3
    if thd is not None:
        score += min(1.0, thd / 1.5) * 0.3
    label = "low" if score < 0.33 else "medium" if score < 0.6 else "high"
    return F(label, 0.3, "heuristic:peak density + crest factor + harmonic distortion", score=round(score, 3),
             crest_db=round(crest, 2), thd=round(thd, 3) if thd is not None else None,
             note="rough estimate; heavily compressed material also scores high")
