"""Export CLAP's text encoder (text model + projection + L2 normalization) to ONNX for SampleIndex serve.

Writes <out>/clap_text.onnx, vocab.json, merges.txt, tokenizer_cases.json (token ids + embeddings for
checking the C# tokenizer and runner against Python), and info.json.

Run: .venv/bin/python scripts/export_clap_text.py /mnt/e/Dev/SampleIndex/models/clap-text
"""

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from huggingface_hub import hf_hub_download, model_info
from transformers import ClapModel, ClapProcessor

MODEL_ID = "laion/larger_clap_music_and_speech"


class TextEncoder(torch.nn.Module):
    def __init__(self, model: ClapModel):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        e = self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        return torch.nn.functional.normalize(e, dim=-1)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    proc = ClapProcessor.from_pretrained(MODEL_ID)
    model = ClapModel.from_pretrained(MODEL_ID).eval()
    enc = TextEncoder(model).eval()

    tok = proc.tokenizer
    t = tok(["a warm detuned analog pad"], return_tensors="pt")
    torch.onnx.export(
        enc, (t["input_ids"], t["attention_mask"]), str(out / "clap_text.onnx"),
        input_names=["input_ids", "attention_mask"], output_names=["embedding"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "embedding": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    # Tokenizer files, from the same snapshot as the weights.
    for name in ("vocab.json", "merges.txt"):
        shutil.copy(hf_hub_download(MODEL_ID, name), out / name)

    cases = [
        "a warm detuned analog pad", "metallic reese bass", "Dusty vinyl Rhodes chords, 90s hip-hop!",
        "kick drum 808 with long tail", "  spaces   and\ttabs ", "café résumé naïve", "drum'n'bass amen break",
        "UPPER lower MiXeD 123 4567", "a person singing la la la", "日本語のボーカル", "emoji 🎹🥁 test", "",
    ]
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out / "clap_text.onnx"), providers=["CPUExecutionProvider"])
    rows, worst = [], 1.0
    for c in cases:
        ids = tok([c], return_tensors="np")
        with torch.no_grad():
            ref = enc(torch.from_numpy(ids["input_ids"]), torch.from_numpy(ids["attention_mask"])).numpy()[0]
        got = sess.run(None, {"input_ids": ids["input_ids"].astype(np.int64), "attention_mask": ids["attention_mask"].astype(np.int64)})[0][0]
        cos = float(np.dot(ref, got))
        worst = min(worst, cos)
        rows.append({"text": c, "ids": ids["input_ids"][0].tolist(), "embedding": [round(float(x), 6) for x in got]})
    (out / "tokenizer_cases.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    try:
        rev = model_info(MODEL_ID).sha
    except Exception:
        rev = "unknown (offline)"
    info = {"model": MODEL_ID, "revision": rev, "max_length": tok.model_max_length, "bos": tok.bos_token_id,
            "eos": tok.eos_token_id, "pad": tok.pad_token_id, "unk": tok.unk_token_id,
            "add_prefix_space": getattr(tok, "add_prefix_space", None), "onnx_vs_torch_min_cosine": worst}
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    for f in sorted(out.iterdir()):
        print(f"{f.stat().st_size/1e6:9.1f} MB  {f.name}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
