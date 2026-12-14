"""Whisper large-v3-turbo: words in vocal samples, with language and a confidence.

Whisper invents text for music and for wordless vocals ("Thank you.", "♪"), so a transcript only
counts as words when the decoder was confident and the text is not one of the usual hallucinations.
Licence: MIT.
"""

from __future__ import annotations

import math
import re
import zlib

import numpy as np
import torch

MODEL_ID = "openai/whisper-large-v3-turbo"
SR = 16000
MAX_S = 30.0

HALLUCINATIONS = {
    "thank you", "thank you.", "thanks for watching", "thanks for watching!", "thank you for watching",
    "you", "bye", "bye.", "so", "okay", "oh", "music", "subtitles by the amara.org community",
    "please subscribe", "i'm sorry", "hmm", "uh", "um", "we'll be right back", "музыка", "музыка музыка",
}
# Subtitle credits and video outros from Whisper's training data, invented for music and noise in any language
# ("Субтитры создавал DimaTorzok", "Редактор субтитров ...", "Продолжение следует...", "Sous-titrage ST' 501",
# "ご視聴ありがとうございました" = thanks for watching, "Hãy subscribe cho kênh Ghiền Mì Gõ ..." = a YouTube outro).
CREDITS = re.compile(r"субтитр|редактор|корректор|продолжение следует|sous-titr|untertit|subtit|amara\.org|torzok"
                     r"|ご視聴|チャンネル登録|字幕|ghiền mì gõ|subscribe cho kênh", re.IGNORECASE)


# Sung syllables without meaning: a riff of these is a wordless vocal, not lyrics.
VOCABLES = {
    "la", "da", "ba", "bu", "du", "do", "doo", "dum", "dun", "di", "dee", "na", "nah", "oh", "ooh", "oo", "ah", "aah",
    "uh", "huh", "hm", "hmm", "mm", "mmm", "yeah", "yea", "ye", "hey", "ay", "aye", "ayy", "eh", "whoa", "woah", "wo",
    "woo", "ha", "ho", "hoo", "ya", "yo", "o", "a", "ba-dum", "ta", "pa", "ra", "ri", "re", "le", "lo", "ma", "mi",
}


def _clean(text: str) -> str:
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)|[♪♫]+", " ", text)
    return re.sub(r"\s+", " ", t).strip()


class Whisper:
    def __init__(self, device: str = "cuda", model_id: str = MODEL_ID):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.model_id = model_id
        self.proc = WhisperProcessor.from_pretrained(model_id)
        try:
            self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype)
        except TypeError:
            self.model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=self.dtype)
        self.model.to(device).eval()
        self.model.generation_config.max_length = None  # we set max_new_tokens; avoids a warning per batch
        self.special = set(self.proc.tokenizer.all_special_ids)
        l2i = getattr(self.model.generation_config, "lang_to_id", None) or {}
        self.id_to_lang = {int(i): t.strip("<|>") for t, i in l2i.items()}
        self.special |= set(self.id_to_lang)
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()

    @torch.no_grad()
    def transcribe(self, clips16: list[np.ndarray], max_new_tokens: int = 96) -> list[dict]:
        feats = self.proc.feature_extractor([c.astype(np.float32) for c in clips16], sampling_rate=SR,
                                            return_tensors="pt").input_features.to(self.device, self.dtype)
        out = self.model.generate(feats, task="transcribe", return_dict_in_generate=True, output_scores=True,
                                  max_new_tokens=max_new_tokens)
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True).float().cpu().numpy()
        seqs = out.sequences.cpu().numpy()
        gen = seqs[:, -scores.shape[1]:]
        # generate() detects the language itself; its token is in the prompt part of each sequence.
        langs = []
        for s in seqs:
            lang = next((self.id_to_lang[t] for t in s[:4] if t in self.id_to_lang), None)
            if lang is None:
                lang = next((self.id_to_lang[t] for t in s if t in self.id_to_lang), None)
            langs.append(lang)
        res = []
        for i in range(len(clips16)):
            mask = np.array([t not in self.special for t in gen[i]])
            lp = scores[i][mask]
            lp = lp[np.isfinite(lp)]
            conf = float(math.exp(lp.mean())) if lp.size else 0.0
            raw = self.proc.tokenizer.decode(gen[i], skip_special_tokens=True).strip()
            text = _clean(raw)
            words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text)
            cr = len(text.encode()) / max(1, len(zlib.compress(text.encode()))) if text else 0.0
            hallucination = (text.lower().strip(" .!?,") in {h.strip(" .!?,") for h in HALLUCINATIONS}
                             or bool(CREDITS.search(text)))
            # Split hyphenated syllables ("ba-da-da") too; non-Latin repeats like "だだだ" count as vocables.
            sylls = [s for w in words for s in w.lower().split("-") if s]
            latin = bool(re.search(r"[A-Za-z]", text))
            vocables = bool(sylls) and (all(s in VOCABLES for s in sylls) or (not latin and cr >= 2.4))
            has_words = bool(words) and conf >= 0.45 and cr < 2.4 and not hallucination and not vocables
            res.append({"text": text if has_words else "", "raw": raw, "language": langs[i] if has_words else None,
                        "words": len(words) if has_words else 0, "confidence": round(conf, 3),
                        "compression_ratio": round(cr, 2), "has_words": has_words, "vocables": vocables})
        return res
