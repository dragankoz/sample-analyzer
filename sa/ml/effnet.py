"""Discogs-EffNet (Essentia/MTG) embeddings and Discogs-400 genre/style on the GPU via ONNX Runtime,
plus the MTG-Jamendo mood/theme and instrument classification heads.

The front end is Essentia's own TensorflowInputMusiCNN mel spectrogram (16 kHz, 512/256, 96 bands),
cut into 128-frame patches with a 62-frame hop, as in Essentia's TensorflowPredictEffnetDiscogs. The
ONNX model is the dynamic-batch export of the same network, so short one-shots don't pay for a fixed
batch of 64 patches. Genre comes from the network's own 400-class Discogs output. Model licence:
CC BY-NC-SA 4.0 (non-commercial use).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "essentia"
SR = 16000
FRAME, HOP, BANDS = 512, 256, 96
PATCH, PATCH_HOP = 128, 62
MIN_S = PATCH * HOP / SR  # ~2.05 s: one full patch

EFFNET = "discogs-effnet-bsdynamic-1"
HEADS = {
    "mood": "mtg_jamendo_moodtheme-discogs-effnet-1",
    "instrument": "mtg_jamendo_instrument-discogs-effnet-1",
}


def mel_patches(audio16: np.ndarray, loop: bool) -> np.ndarray:
    """(n_patches, 128, 96) float32. Audio shorter than one patch is tiled (loops) or zero-padded."""
    import essentia.standard as es

    need = int(MIN_S * SR) + FRAME
    if len(audio16) < need:
        reps = int(np.ceil(need / max(len(audio16), 1)))
        audio16 = np.tile(audio16, reps)[:need] if loop else np.pad(audio16, (0, need - len(audio16)))
    mel = es.TensorflowInputMusiCNN()
    frames = [mel(fr) for fr in es.FrameGenerator(audio16.astype(np.float32), frameSize=FRAME, hopSize=HOP,
                                                  startFromZero=True, lastFrameToEndOfFile=True)]
    m = np.asarray(frames, dtype=np.float32)
    if len(m) < PATCH:
        m = np.pad(m, ((0, PATCH - len(m)), (0, 0)))
    starts = range(0, len(m) - PATCH + 1, PATCH_HOP)
    return np.stack([m[s:s + PATCH] for s in starts])


def _outputs(meta: dict, purpose: str) -> str:
    return [o["name"] for o in meta["schema"]["outputs"] if o.get("output_purpose") == purpose][0]


class EffNet:
    def __init__(self, device: str = "cuda"):
        import onnxruntime as ort

        try:
            ort.preload_dlls()  # use the CUDA/cuDNN libraries that come with the torch wheels
        except Exception:  # noqa: BLE001
            pass
        # HEURISTIC: no exhaustive cuDNN search for every new batch size.
        prov = ([("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
                if device == "cuda" else ["CPUExecutionProvider"])
        so = ort.SessionOptions()
        so.log_severity_level = 3
        meta = json.loads((MODEL_DIR / f"{EFFNET}.json").read_text())
        self.sess = ort.InferenceSession(str(MODEL_DIR / f"{EFFNET}.onnx"), so, providers=prov)
        self.provider = self.sess.get_providers()[0]
        self.inp = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]
        # ONNX output names differ from the TF names in the JSON; pick them by width.
        by_dim = {o.shape[-1]: o.name for o in self.sess.get_outputs()}
        self.genres = meta["classes"]
        self.emb_out, self.pred_out = by_dim[1280], by_dim[len(self.genres)]
        self.heads = {}
        for key, name in HEADS.items():
            hm = json.loads((MODEL_DIR / f"{name}.json").read_text())
            hs = ort.InferenceSession(str(MODEL_DIR / f"{name}.onnx"), so, providers=["CPUExecutionProvider"])
            n = len(hm["classes"])
            outs = hs.get_outputs()
            # The predictions output is the sigmoid one; it has the class count as width (the logits do too,
            # so prefer the name that mentions it).
            cand = [o.name for o in outs if o.shape and o.shape[-1] == n]
            pred = next((c for c in cand if "igmoid" in c), cand[-1])
            self.heads[key] = (hs, hs.get_inputs()[0].name, pred, hm["classes"])

    def run(self, patch_sets: list[np.ndarray], max_batch: int = 256) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per file: ((n_patches, 1280) embeddings, (n_patches, 400) genre activations)."""
        allp = np.concatenate(patch_sets)
        embs, preds = [], []
        for i in range(0, len(allp), max_batch):
            b = allp[i:i + max_batch]
            n = len(b)
            pad = (-n) % 32  # few distinct batch shapes
            if pad:
                b = np.concatenate([b, np.zeros((pad, *b.shape[1:]), b.dtype)])
            e, p = self.sess.run([self.emb_out, self.pred_out], {self.inp: b})
            embs.append(e[:n])
            preds.append(p[:n])
        e, p = np.concatenate(embs), np.concatenate(preds)
        res, k = [], 0
        for ps in patch_sets:
            res.append((e[k:k + len(ps)], p[k:k + len(ps)]))
            k += len(ps)
        return res

    def classify(self, patch_emb: np.ndarray, genre_act: np.ndarray) -> dict[str, list[tuple[str, float]]]:
        """Activations averaged over patches, sorted high to low."""
        g = genre_act.mean(axis=0)
        res = {"genre": [(self.genres[j], float(g[j])) for j in np.argsort(-g)]}
        for key, (sess, inp, out, classes) in self.heads.items():
            shape = sess.get_inputs()[0].shape
            x = patch_emb.astype(np.float32)
            if len(shape) == 1:  # exported for a single vector
                p = np.mean([sess.run([out], {inp: v})[0] for v in x], axis=0)
            else:
                p = sess.run([out], {inp: x})[0].mean(axis=0)
            res[key] = [(classes[j], float(p[j])) for j in np.argsort(-p)]
        return res
