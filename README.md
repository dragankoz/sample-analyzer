# sample-analyzer

The analysis half of a system that makes a large sample library (~137k files) searchable from Claude. It listens
to every WAV, AIFF, RX2 and MP3 file and writes what it finds into one `metadata.json` per pack folder. It also
writes embeddings and transcribed MIDI. [SampleIndex](https://github.com/dragankoz/SampleIndex) (C#, Windows) runs
it, builds the SQLite index and serves it to Claude over MCP.

## What it extracts

- **Stage 1** (CPU workers + CLAP on the GPU):
  - loudness, peaks, stereo, envelope, timbre;
  - tempo, key, root note, loop length;
  - category, role and genre from file and folder names and from CLAP zero-shot;
  - CLAP embedding, audio fingerprint, duplicates.
- **Stage 2** (GPU):
  - genre, style, mood and instruments from Discogs-EffNet;
  - MERT embedding;
  - lyrics from Whisper, plus a check that tells speech from singing;
  - melody MIDI from Basic Pitch;
  - drum MIDI and 16-step patterns from ADTOF.

Every value comes with a confidence and a source. Confident disagreements between sources go to a review queue.

## Quick start (WSL2)

Normally you run `SampleIndex.exe run --stage2` on Windows. It runs both stages on new pack folders and rebuilds
the index. By hand, from this folder:

```bash
uv sync                                                                    # stage-1 environment (.venv)
.venv/bin/sa pack "/mnt/j/Wav/Some Pack" --root /mnt/j/Wav                  # stage 1 for one pack
.venv-s2/bin/python -m sa.ml.stage2 --root /mnt/j/Wav --only "Some Pack"    # stage 2 for that pack
```

Requirements: an NVIDIA GPU with CUDA 13, Python 3.14 and `uv`. You also need a separate stage-2 environment
(`.venv-s2`, from `requirements-s2.txt`) and model weights that are not in git. [AGENTS.md](AGENTS.md) explains
how to set them up.

## Documentation

[AGENTS.md](AGENTS.md) has the full picture:
- how the two repos fit together;
- the code map;
- every analysis step and the `metadata.json` format;
- re-running packs;
- environment setup;
- known issues and ideas.
