"""MERT-v1-95M music embeddings (768-d): every hidden layer averaged over time, then over layers.

The model code is a reviewed, vendored copy (sa/ml/mert), so no remote code is downloaded or run.
Weights are pinned to one Hugging Face revision. Licence: CC BY-NC 4.0 (non-commercial use).
"""

from __future__ import annotations

import numpy as np
import torch

REPO = "m-a-p/MERT-v1-95M"
REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
SR = 24000
MAX_S = 10.0


class Mert:
    def __init__(self, device: str = "cuda"):
        from transformers import Wav2Vec2FeatureExtractor

        from .mert.modeling_MERT import MERTModel

        self.device = device
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(REPO, revision=REVISION)
        self.model = MERTModel.from_pretrained(REPO, revision=REVISION).to(device).eval()
        # transformers 5 no longer returns per-layer outputs from this encoder, so capture them with hooks.
        self._layers: list[torch.Tensor] = []
        for layer in self.model.encoder.layers:
            layer.register_forward_hook(self._hook)

    def _hook(self, _mod, _inp, out):
        self._layers.append(out[0] if isinstance(out, (tuple, list)) else out)

    @torch.no_grad()
    def embed(self, clip24: np.ndarray) -> np.ndarray:
        """Mean over time of each of the 12 transformer layers, averaged over layers, L2-normalized."""
        x = clip24.astype(np.float32)
        if len(x) < SR // 2:  # the conv front end needs some length; pad very short hits to 0.5 s
            x = np.pad(x, (0, SR // 2 - len(x)))
        inp = self.fe(x, sampling_rate=SR, return_tensors="pt")
        self._layers = []
        self.model(inp["input_values"].to(self.device))
        hs = torch.stack(self._layers)  # (12, 1, T, 768)
        self._layers = []
        v = hs.mean(dim=2).mean(dim=0)[0]
        return torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy()
