"""Audio-to-MIDI: Basic Pitch (Spotify, Apache-2.0, ONNX) for melodic/bass/vocal material and
ADTOF (Frame_RNN, PyTorch port; weights CC BY-NC-SA 4.0) for drum loops.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
import torch

from ..midi import _ks_key, _max_poly
from ..music import midi_to_name

DRUM_NAMES = {35: "kick", 38: "snare", 47: "tom", 42: "hihat", 49: "cymbal"}
ADTOF_WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "adtof" / "adtof_frame_rnn_pytorch_weights.pth"


class BasicPitch:
    def __init__(self, device: str = "cuda"):
        with contextlib.redirect_stderr(io.StringIO()):
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import Model
        self.model = Model(ICASSP_2022_MODEL_PATH)
        if device == "cuda":
            # basic-pitch opens its ONNX model on the CPU only; swap in a GPU session of the same file.
            import onnxruntime as ort

            try:
                ort.preload_dlls()
            except Exception:  # noqa: BLE001
                pass
            so = ort.SessionOptions()
            so.log_severity_level = 3
            sess = ort.InferenceSession(str(ICASSP_2022_MODEL_PATH), so, providers=[
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"])
            if sess.get_providers()[0] == "CUDAExecutionProvider":
                self.model.model = sess

    def run(self, audio_path: str, bpm: float | None, midi_out: Path) -> dict:
        from basic_pitch.inference import predict

        with contextlib.redirect_stdout(io.StringIO()):  # it prints a line per file
            _, midi, events = predict(audio_path, self.model, midi_tempo=bpm or 120.0, minimum_note_length=80.0)
        midi_out.parent.mkdir(parents=True, exist_ok=True)
        midi.write(str(midi_out))
        if not events:
            return {"note_count": 0}
        beat = 60.0 / (bpm or 120.0)
        notes = [(s / beat, (e - s) / beat, int(p), int(127 * a), 0) for s, e, p, a, *_ in events]
        pitches = [n[2] for n in notes]
        dur = max(e for _, e, *_ in events)
        return {
            "note_count": len(notes),
            "lowest": midi_to_name(min(pitches)),
            "highest": midi_to_name(max(pitches)),
            "max_polyphony": _max_poly(notes),
            "notes_per_s": round(len(notes) / max(dur, 0.1), 2),
            "key": _ks_key(notes),
        }


class Adtof:
    def __init__(self, device: str = "cuda"):
        from .adtof.audio import create_adtof_processor
        from .adtof.model import create_frame_rnn_model, load_pytorch_weights

        self.device = device
        self.proc = create_adtof_processor()
        m = create_frame_rnn_model(self.proc.get_n_bins())
        with contextlib.redirect_stdout(io.StringIO()):
            m = load_pytorch_weights(m, str(ADTOF_WEIGHTS), strict=False)
        self.model = m.to(device).eval()

    @torch.no_grad()
    def run(self, audio44: np.ndarray, bpm: float | None, bars: float | None, midi_out: Path,
            beats_per_bar: int = 4) -> dict:
        import pretty_midi

        from .adtof.post_processing import FRAME_RNN_THRESHOLDS, LABELS_5, PeakPicker

        lead = int(0.05 * 44100)  # a little silence so a hit on the downbeat is picked too
        x = np.concatenate([np.zeros(lead, np.float32), audio44.astype(np.float32)])
        spec = self.proc.apply_filterbank(self.proc.compute_stft(x)).T[:, :, None]
        pred = self.model(torch.from_numpy(np.ascontiguousarray(spec))[None].to(self.device)).cpu().numpy()
        peaks = PeakPicker(FRAME_RNN_THRESHOLDS, fps=100).pick(pred, LABELS_5)[0]
        peaks = {k: [t - 0.05 for t in v if t >= 0.04] for k, v in peaks.items()}

        pm = pretty_midi.PrettyMIDI(initial_tempo=bpm or 120.0)
        inst = pretty_midi.Instrument(program=0, is_drum=True, name="drums (ADTOF)")
        for pitch, times in peaks.items():
            for t in times:
                inst.notes.append(pretty_midi.Note(velocity=100, pitch=pitch, start=max(0.0, t), end=max(0.0, t) + 0.1))
        inst.notes.sort(key=lambda n: n.start)
        pm.instruments.append(inst)
        midi_out.parent.mkdir(parents=True, exist_ok=True)
        pm.write(str(midi_out))

        res: dict = {"hits": {DRUM_NAMES[k]: len(v) for k, v in peaks.items()}}
        if bpm and bars and bars >= 1:
            steps_bar = 4 * beats_per_bar
            step_s = 60.0 / bpm / 4
            nb = int(round(bars))
            pat = {}
            for k, times in peaks.items():
                cnt = np.zeros(steps_bar, int)
                for t in times:
                    s = int(round(max(t, 0.0) / step_s))
                    if s < nb * steps_bar:
                        cnt[s % steps_bar] += 1
                need = max(1, int(np.ceil(0.5 * nb)))
                pat[DRUM_NAMES[k]] = "".join("x" if c >= need else "." for c in cnt)
            res["pattern_16ths"] = pat
            res["pattern_note"] = (f"one bar of 16th steps; 'x' = hit in at least half of the {nb} bars "
                                   f"(ADTOF classes: kick, snare, tom, hihat incl. open, cymbal incl. ride)")
            k = pat.get("kick", "")
            res["four_on_the_floor"] = len(k) == 16 and all(k[i] == "x" for i in (0, 4, 8, 12))
            res["hits_per_bar"] = {n: round(v / nb, 2) for n, v in res["hits"].items()}
        return res
