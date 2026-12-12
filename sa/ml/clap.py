"""CLAP (LAION) audio embeddings + zero-shot instrument/role and descriptive tags.

The 512-d embedding lives in the same space as CLAP text embeddings, so the index can later
answer text queries like "warm detuned pad" by cosine similarity.
"""

from __future__ import annotations

import numpy as np
import torch

MODEL_ID = "laion/larger_clap_music_and_speech"

# (category, prompt). Several prompts may map to one category; their probabilities are summed.
CATEGORY_PROMPTS: list[tuple[str, str]] = [
    ("kick", "a single kick drum hit"),
    ("snare", "a single snare drum hit"),
    ("clap", "a hand clap sample"),
    ("hihat", "a hi-hat cymbal hit"),
    ("cymbal", "a crash or ride cymbal"),
    ("tom", "a tom drum hit"),
    ("percussion", "a percussion hit such as a shaker, conga, bongo or rimshot"),
    ("drums", "a drum loop with kick, snare and hi-hats playing a beat"),
    ("bass", "a synth bass line playing low notes"),
    ("bass", "a deep 808 sub bass"),
    ("lead", "a synth lead playing a melody"),
    ("pad", "a soft sustained synth pad"),
    ("pluck", "a short plucked synth sound"),
    ("chord", "synth chord stabs"),
    ("keys", "an electric piano or organ"),
    ("piano", "an acoustic piano"),
    ("guitar", "a guitar"),
    ("strings", "orchestral strings"),
    ("brass", "brass instruments such as trumpet or horns"),
    ("woodwind", "a flute or woodwind instrument"),
    ("mallet", "bells, marimba or kalimba"),
    ("arp", "an arpeggiated synthesizer sequence"),
    ("vocal", "a person singing"),
    ("vocal", "a chopped vocal sample"),
    ("vocal", "a person speaking"),
    ("riser", "a rising riser sound effect building tension"),
    ("downlifter", "a falling downlifter sound effect"),
    ("impact", "a cinematic impact boom"),
    ("sweep", "a whoosh noise sweep transition"),
    ("atmosphere", "an ambient drone atmosphere texture"),
    ("foley", "a field recording of real-world sounds"),
    ("fx", "a glitchy electronic sound effect"),
]

TAG_PROMPTS: dict[str, str] = {
    "dark": "a dark sound", "bright": "a bright sound", "warm": "a warm sound", "cold": "a cold sterile sound",
    "aggressive": "an aggressive sound", "soft": "a soft gentle sound", "punchy": "a punchy sound",
    "distorted": "a distorted dirty sound", "clean": "a clean sound", "lo-fi": "a lo-fi vintage sound",
    "airy": "an airy breathy sound", "deep": "a deep sound", "metallic": "a metallic sound",
    "acoustic": "an acoustic organic sound", "electronic": "an electronic synthetic sound",
    "wide": "a wide stereo sound", "dreamy": "a dreamy sound", "happy": "a happy uplifting sound",
    "sad": "a sad melancholic sound", "energetic": "an energetic sound", "chill": "a chill relaxed sound",
    "tense": "a tense suspenseful sound", "groovy": "a groovy funky sound", "plucky": "a plucky staccato sound",
    "evolving": "an evolving modulated sound", "detuned": "a detuned sound",
}
MOOD_TAGS = ["happy", "sad", "dark", "energetic", "chill", "aggressive", "dreamy", "tense"]


class Clap:
    def __init__(self, device: str = "cuda"):
        from transformers import ClapModel, ClapProcessor

        self.device = device
        self.processor = ClapProcessor.from_pretrained(MODEL_ID)
        self.model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()
        self.model.half() if device == "cuda" else None
        with torch.no_grad():
            self.cat_names = [c for c, _ in CATEGORY_PROMPTS]
            self.cat_text = self._text([p for _, p in CATEGORY_PROMPTS])
            self.tag_names = list(TAG_PROMPTS)
            self.tag_text = self._text(list(TAG_PROMPTS.values()))
        self.scale = float(self.model.logit_scale_a.detach().exp().float()) if hasattr(self.model, "logit_scale_a") else 30.0

    def _text(self, prompts: list[str]) -> torch.Tensor:
        t = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        e = self.model.get_text_features(**t)
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        return torch.nn.functional.normalize(e.float(), dim=-1)

    @torch.no_grad()
    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        audio = [c.astype(np.float32) for c in clips]
        try:
            inp = self.processor(audio=audio, sampling_rate=48000, return_tensors="pt")
        except TypeError:
            inp = self.processor(audios=audio, sampling_rate=48000, return_tensors="pt")
        inp = {k: (v.to(self.device).half() if v.dtype == torch.float32 else v.to(self.device)) for k, v in inp.items()}
        e = self.model.get_audio_features(**inp)
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    def classify(self, emb: np.ndarray) -> list[dict]:
        """Zero-shot category + tags for a batch of normalized embeddings."""
        e = torch.from_numpy(emb).to(self.device)
        cat_logits = self.scale * e @ self.cat_text.T
        p = torch.softmax(cat_logits, dim=-1).cpu().numpy()
        tag_sim = (e @ self.tag_text.T).cpu().numpy()
        out = []
        for i in range(emb.shape[0]):
            agg: dict[str, float] = {}
            for name, prob in zip(self.cat_names, p[i]):
                agg[name] = agg.get(name, 0.0) + float(prob)
            top = sorted(agg.items(), key=lambda kv: -kv[1])[:3]
            sims = tag_sim[i]
            z = (sims - sims.mean()) / (sims.std() + 1e-6)
            tags = [(self.tag_names[j], float(z[j])) for j in np.argsort(-z)[:6] if z[j] > 0.8]
            mood_idx = [self.tag_names.index(t) for t in MOOD_TAGS]
            mz = z[mood_idx]
            mood = (MOOD_TAGS[int(np.argmax(mz))], float(np.max(mz)))
            out.append({"top": top, "tags": tags, "mood": mood})
        return out
