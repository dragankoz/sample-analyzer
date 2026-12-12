"""Check the ONNX EffNet pipeline against Essentia's reference TensorflowPredictEffnetDiscogs (bs64 .pb)."""

import sys
import time

import numpy as np
import soundfile as sf
import soxr

from sa.ml.effnet import MODEL_DIR, EffNet, mel_patches

paths = sys.argv[1:]
net = EffNet()
print("provider", net.provider, "outputs", net.out_names)
import essentia.standard as es

ref = es.TensorflowPredictEffnetDiscogs(graphFilename=str(MODEL_DIR / "discogs-effnet-bs64-1.pb"), output="PartitionedCall:1")
for p in paths:
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    a = soxr.resample(x.mean(axis=1), sr, 16000).astype(np.float32)
    t = time.time()
    ps = mel_patches(a, loop=True)
    (e, g), = net.run([ps])
    t1 = time.time() - t
    t = time.time()
    r = ref(a) if len(a) > 16000 * 2.2 else None
    t2 = time.time() - t
    c = net.classify(e, g)
    msg = f"{p.rsplit('/', 1)[-1]}: patches {len(ps)}  onnx {t1 * 1000:.0f} ms  essentia-tf {t2 * 1000:.0f} ms"
    if r is not None:
        n = min(len(r), len(e))
        cos = np.sum(r[:n] * e[:n], 1) / (np.linalg.norm(r[:n], axis=1) * np.linalg.norm(e[:n], axis=1))
        msg += f"  ref patches {len(r)}  cosine min {cos.min():.4f} mean {cos.mean():.4f}"
    print(msg)
    for k, v in c.items():
        print(f"   {k}: " + ", ".join(f"{n} {s:.2f}" for n, s in v[:4]))
