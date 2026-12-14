# sample-analyzer

The analysis half of a two-repo system that makes a ~137k-file sample library (`J:\Wav`) searchable from Claude.
This repo (Python, runs in WSL2 Ubuntu-26.04 on the GPU) listens to every sample and writes what it finds
into one `metadata.json` per pack. The other repo, **SampleIndex** (C#, Windows, `E:\Dev\SampleIndex`),
drives the runs, builds the SQLite index and serves it to Claude over MCP. Read its `AGENTS.md` too.

## Quick start

Normally you don't run this repo directly: `SampleIndex.exe run` on Windows calls it through `wsl.exe`.

```powershell
# Windows: analyze packs that are new under J:\Wav (stage 1 + 2), then rebuild the index
E:\Dev\SampleIndex\bin\publish\SampleIndex.exe run --stage2
```

Running it by hand inside WSL (`cd ~/sample-analyzer`):

```bash
.venv/bin/sa library --root /mnt/j/Wav                 # stage 1, every pack without metadata.json
.venv/bin/sa pack "/mnt/j/Wav/Some Pack" --root /mnt/j/Wav   # stage 1, one pack (always redone)
.venv/bin/sa library --root /mnt/j/Wav --stage2         # stage 1, then stage 2 (run in .venv-s2 as a child process)
.venv-s2/bin/python -m sa.ml.stage2 --root /mnt/j/Wav   # stage 2, every pack whose metadata.json lacks stage 2
.venv-s2/bin/python -m sa.ml.stage2 --only "Some Pack" --redo
.venv-s2/bin/python -m sa.ml.stage2 --redo --from "Some Pack"   # resume a stopped --redo: skips packs sorted before it
.venv/bin/sa file "/mnt/j/Wav/Some Pack/kick.wav"       # print one file's stage-1 record (debugging)
```

Then rebuild the index on Windows: `SampleIndex.exe index`. The index is not updated by this repo.

## How the two repos fit together

```
J:\Wav\<pack>\...audio...          (library root; every top-level folder is a "pack")
   │
   ├─ SampleIndex rex      (Windows)  RX2 → WAV + slice info in J:\Wav\_analysis\rex\
   ├─ sa (stage 1)         (WSL, this repo, .venv)     → J:\Wav\<pack>\metadata.json
   │                                                     + _analysis\embeddings\<pack>\clap.npy
   ├─ sa.ml.stage2         (WSL, this repo, .venv-s2)  → merges into metadata.json
   │                                                     + _analysis\embeddings\<pack>\{effnet,mert}.npy
   │                                                     + _analysis\midi\...\*.notes.mid / *.drums.mid
   ├─ SampleIndex index    (Windows)  all metadata.json + embeddings → J:\Wav\samples.db
   └─ SampleIndex serve    (Windows)  MCP server over samples.db  ← Claude desktop / Claude Code
```

- `SampleIndex run` = rex (if any .rx2) → stage 1 → stage 2 (with `--stage2`) → index. It calls this repo as
  `wsl.exe -d Ubuntu-26.04 --cd ~/sample-analyzer -e env PYTHONUNBUFFERED=1 ... .venv/bin/sa ...`.
- The contract between the repos is the `metadata.json` format (schema `sample-analyzer/1`, below) and the
  embedding sidecars. Change either and you must update `E:\Dev\SampleIndex\Indexer.cs` to match.
- Paths inside `metadata.json` are Windows-style and relative to the library root (`Pack\Sub\file.wav`),
  so the index and MCP server can turn them into `J:\Wav\...` without knowing about WSL.
- The MCP server embeds text queries with the CLAP *text* encoder exported to ONNX by
  `scripts/export_clap_text.py` (see "CLAP text model" below). The audio embeddings it compares against are
  made here by the same CLAP model, so the two must stay the same model and revision.

## Searching the results (MCP server)

This repo has no server. SampleIndex serves the index to Claude as the **sample-library** MCP server
(`SampleIndex.exe serve`, registered in the Claude desktop app and Claude Code). Its tools: `library_overview`,
`search_samples` (filters + words), `describe_sound` (text → CLAP), `similar_samples` (CLAP / EffNet / MERT
neighbours), `get_sample`, `list_packs`, `run_sql`. Ask Claude things like "124 BPM house drum loops that are four
on the floor", "a warm detuned analog pad", "10 samples that sound like `<path>` from other packs". Registration,
all filters and more examples are in SampleIndex's `AGENTS.md`. What the tools can filter on is whatever this repo
writes, so a new analysis field only becomes searchable once `Indexer.cs` maps it to a column.

## Files and locations

| What | Where |
|---|---|
| This repo | `~/sample-analyzer` in WSL (`\\wsl.localhost\Ubuntu-26.04\home\dragan\sample-analyzer`), GitHub `dragankoz/sample-analyzer` (private), branch `main` |
| WSL distro | `Ubuntu-26.04`, WSL2, stored at `E:\WSL\Ubuntu-26.04`; GPU: RTX 4070 Laptop 8 GB, CUDA 13.2 |
| Library root | `J:\Wav` = `/mnt/j/Wav` |
| Per-pack output | `J:\Wav\<pack>\metadata.json` (the only file this tool writes inside pack folders) |
| Everything else | `J:\Wav\_analysis\` — `embeddings\<pack>\{clap,effnet,mert}.npy` + `.ids.json`, `midi\` (transcribed MIDI, mirrors the pack tree), `rex\` (decoded RX2 from SampleIndex) |
| Index | `J:\Wav\samples.db` (built by SampleIndex, ~3.8 GB) |
| Stage-1 env | `.venv` (uv, `pyproject.toml` + `uv.lock`; torch from the cu132 index); entry point `.venv/bin/sa` |
| Stage-2 env | `.venv-s2` (separate: its torch/transformers/basic-pitch pins conflict with stage 1); versions in `requirements-s2.txt` |
| Local model weights | `models/essentia/*.pb|*.onnx` (Essentia, essentia.upf.edu/models), `models/adtof/*.pth` (ADTOF). Not in git; the `.json` model descriptions are. |
| Hugging Face models | `~/.cache/huggingface/hub`: `laion/larger_clap_music_and_speech`, `m-a-p/MERT-v1-95M`, `openai/whisper-large-v3-turbo` |
| Tools | `fpcalc` (chromaprint) from apt, `uv` at `~/.local/bin/uv` |

### Code map

| File | Role |
|---|---|
| `sa/cli.py` | `sa pack | library | file` (stage 1); `--stage2` then starts `.venv-s2/bin/python -m sa.ml.stage2` for the same packs |
| `sa/pack.py` | `PackRunner`: file discovery, worker pool, CLAP batches on GPU, category decision, duplicates, MIDI linking, writes `metadata.json` atomically |
| `sa/worker.py` | Per-file DSP analysis (runs in 16 spawned processes) |
| `sa/dsp.py` | Signal analysis: loudness, envelope, timbre, tempo, key, pitch, loop checks |
| `sa/names.py` | Parsing pack/folder/file names: category, BPM, key, genre, variant (`FAMILY` maps categories to roles) |
| `sa/fields.py` | The `F(value, confidence, source, ...)` field format and `decide()` for merging candidates |
| `sa/music.py` | Keys, Camelot codes, key relations |
| `sa/midi.py` | Links MIDI files shipped in a pack to their loops |
| `sa/chunks.py` | WAV/AIFF chunk reading (embedded tempo, root note, loop points, ACID/Apple loop data) |
| `sa/ml/clap.py` | CLAP audio embeddings + zero-shot category/tags/mood |
| `sa/ml/stage2.py` | Stage 2 driver (EffNet, MERT, Whisper, Basic Pitch, ADTOF) |
| `sa/ml/effnet.py`, `mert_embed.py`, `whisper.py`, `transcribe.py` | Stage-2 model wrappers |
| `sa/ml/adtof/`, `sa/ml/mert/` | Vendored third-party model code (ADTOF port, MERT `trust_remote_code` files) — reviewed, loaded locally |
| `scripts/` | One-off checks and benchmarks (below); `export_clap_text.py` is the only one the other repo depends on |

| Script | Use |
|---|---|
| `export_clap_text.py` | CLAP text encoder → ONNX for `SampleIndex serve` (see "CLAP text model") |
| `check_db.py` | Sanity-check `samples.db` with the kinds of queries the MCP server runs |
| `inspect_pack.py` | Digest of one pack's `metadata.json`: summary, review reasons, per-folder decisions |
| `check_effnet.py` | ONNX EffNet pipeline vs Essentia's reference TensorFlow model |
| `try_files.py`, `try_clap.py`, `debug_pitch.py` | Quick checks of the CPU worker, CLAP labels, pitch detection |
| `bench_whisper.py`, `io_bench.py`, `pool_bench.py`, `profile_worker.py` | Speed measurements used to tune batch sizes and workers |

### Rebuilding the environments
Both venvs were made with uv 0.13 and Python 3.14 (`.python-version`).

- `.venv`: `uv sync` (from `pyproject.toml` + `uv.lock`; torch comes from the PyTorch cu132 index configured there).
- `.venv-s2`: `uv venv .venv-s2`, then `uv pip install --python .venv-s2/bin/python -r requirements-s2.txt
  --extra-index-url https://download.pytorch.org/whl/cu132` (the list pins `torch==2.15.0+cu132`,
  `transformers==5.27.0`, `essentia-tensorflow`, `basic-pitch==0.4.0`, `librosa==1.0.1`, `onnxruntime-gpu`).
  These commands are a reconstruction, not re-tested from scratch.
- Weights not in git: Essentia models (`.pb` / `.onnx`, names in `models/essentia/*.json`) from
  essentia.upf.edu/models, ADTOF weights (`models/adtof/adtof_frame_rnn_pytorch_weights.pth`) from
  github.com/xavriley/ADTOF-pytorch (CC BY-NC-SA 4.0); Hugging Face models download into `~/.cache/huggingface`
  on first use.
- `fpcalc` (Chromaprint) from apt, installed as root (`wsl -u root apt install libchromaprint-tools`).

## Adding new samples / re-indexing

1. Put each new pack in its own **top-level folder** under `J:\Wav` (subfolders inside it are fine).
   Analyzed formats: `.wav .wave .aif .aiff .aifc .rx2 .mp3` (`AUDIO_EXT` in `sa/pack.py`); anything else is ignored.
   Folders starting with `.` and `_analysis` are ignored; `__MACOSX` and `._*` files are skipped.
2. On Windows: `SampleIndex.exe run --stage2`. Packs that already have `metadata.json` are skipped by
   stage 1, packs that already list stage 2 are skipped by stage 2, and the index is rebuilt from scratch
   at the end (~1 minute for the whole library; the MCP server can keep running: the database is swapped in atomically).
3. Files added to an **existing** pack, or a pack you want redone: `SampleIndex.exe run --stage2 --pack "<folder>"`
   (stage 1 always redoes named packs, which resets stage 2 for them). `--redo` without `--pack` redoes everything
   (stage 1 for 250 packs is many hours; stage 2 alone took ~4.5 h).
4. Check the log for `FAILED` and `failures` lines. The last full run used `--workers 12` (default 16) to
   save memory; lower it if WSL runs out of RAM.

RX2 files are decoded on Windows by `SampleIndex rex` (needs the REX Shared Library) before stage 1 sees them;
`run` does that automatically.

## The analysis

### Stage 1 (`.venv`, `sa`) — every file
CPU workers per file plus CLAP on the GPU. Per sample:

- **file**: format, size, md5 of the audio data, RX2 origin
- **technical**: duration, sample rate, bit depth, channels, LUFS, true/sample peak, RMS, crest factor,
  leading/trailing silence, clipping, DC offset, stereo width/correlation, mono compatibility, bandwidth
  cutoff (lowpassed?), click at the loop point
- **envelope**: attack, decay, tail, sustain level, onset count, percussive vs tonal ratio
- **timbre**: brightness, noisiness, rolloff, energy in 6 bands (sub … air), reverb and saturation estimates
- **metadata**: type (loop / one-shot), category (kick, bass, pad, vocal, …), role (drums / bass / melodic /
  vocal / fx), variant (e.g. open/closed hi-hat), BPM, genre from names
- **loop**: bar count and whether it fits the BPM, swing, linked pack MIDI file
- **pitch**: key (+ Camelot code), root note (note, MIDI number, cents, Hz)
- **ml**: CLAP 512-d embedding (loudest 10 s window), CLAP zero-shot category top 3, tags, mood, chromaprint,
  duplicates (identical audio, identical fingerprint, or CLAP cosine ≥ 0.985 with matching length)
- **review**: reasons a human should check this sample (sources disagree confidently)

Values come from several sources — embedded WAV/AIFF chunks, file/folder/pack names, DSP, CLAP — and are merged
by `fields.decide()`. Name labels from the pack author usually win within the same family; a confident
cross-family conflict goes to the review queue instead.

### Stage 2 (`.venv-s2`, `python -m sa.ml.stage2`) — packs that finished stage 1
- **Discogs-EffNet** (ONNX): 1280-d embedding for every sample; Discogs-400 genre/style for loops ≥ 1.5 s;
  MTG-Jamendo mood/theme and instruments for loops and one-shots ≥ 4 s
- **MERT-v1-95M**: 768-d embedding (same window as CLAP)
- **Whisper large-v3-turbo**: lyrics, language, word/vocable detection for vocal samples
- **Speech probe** (Whisper again): samples ≥ 3 s whose category is CLAP's guess (not from names) and not vocal.
  Clear speech (≥ 10 words, confidence ≥ 0.75, ≥ 0.4 words/s; thresholds from a dry run, in `stage2.py`) is
  relabeled `category vocal / variant spoken / type one-shot`, keeps the transcript as lyrics, and loses its
  DSP tempo, key, root note, bars, genre and transcribed MIDI. CLAP's guess stays in `category.alternatives`; the
  stage-1 sections are saved in `stage2_relabel` so `--redo` starts clean. Old crackly speech recordings are what
  CLAP gets wrong (it called the Great Speeches pack brass/woodwind/cymbal).
- **Singing check** for the probe's hits: clear words are often singing that CLAP took for lead, guitar or clap.
  CLAP's zero-shot "singing" vs "speaking" probability on the stored stage-1 embedding (`SING_PROMPTS` /
  `SPEAK_PROMPTS`, ≥ `SUNG_MIN` 0.5) decides. Singing only becomes `category vocal` (source
  `whisper + clap: sung`) and keeps its type, tempo, key, MIDI and genre; speech gets the relabel above. The
  category note shows the CLAP value either way. CLAP's text tower is loaded once per run, on the CPU, at the
  first probe hit.
- Whisper output matching subtitle credits or video outros ("Субтитры создавал DimaTorzok", "Продолжение
  следует...", "Sous-titrage …", "ご視聴ありがとうございました", "Hãy subscribe cho kênh Ghiền Mì Gõ …") is treated as
  a hallucination (`whisper.CREDITS`).
- **Basic Pitch**: MIDI for melodic/bass/vocal loops and chordal one-shots → `_analysis\midi\…\*.notes.mid`,
  plus a key from the notes that can confirm the decided key
- **ADTOF**: drum MIDI + 16-step kick/snare/hi-hat pattern + four-on-the-floor for drum loops → `*.drums.mid`

Stage 2 is undone and redone cleanly with `--redo` (`Stage2._reset`).

### metadata.json format (schema `sample-analyzer/1`)
Top level: `schema`, `generator`, `created`, `pack`, `path`, `about`, `stages_completed` ([1] or [1, 2]),
`models`, `summary`, `review_queue`, `midi_files`, `samples`, and after stage 2 `stage2`.
Each sample: `id` (hash of the relative path), `path`, `folder`, `filename`, then sections (`file`, `technical`,
`envelope`, `timbre`, `metadata`, `loop`, `pitch`, `ml`, `vocal`) of **fields**:

```json
{"value": "A minor", "confidence": 0.82, "source": "filename", "alternatives": [...], "camelot": "8A"}
```

Conventions: notes use scientific pitch (MIDI 60 = C4; Ableton shows C3); keys use sharps; sources starting
with `heuristic:` are rough; files that failed have `error` and no sections.

## CLAP text model (for SampleIndex serve)
`scripts/export_clap_text.py <outdir>` (run with `.venv-s2/bin/python`, needs `onnx`) exports the CLAP text
encoder to ONNX plus the tokenizer files and 12 test cases. Output lives in
`E:\Dev\SampleIndex\models\clap-text\` (`/mnt/e/Dev/SampleIndex/models/clap-text`). Re-run it only if the CLAP
model or revision changes (current revision `195c3a3e68faebb3e2088b9a79e79b43ddbda76b`), then re-run stage 1
on every pack so the audio embeddings match, and check with `SampleIndex serve --selftest`.

## Working in this repo

- **Scripts through PowerShell:** inline bash or Python passed via `wsl.exe` from PowerShell 5.1 gets mangled.
  Write a script file (no BOM, LF) and run `wsl -d Ubuntu-26.04 --cd /home/dragan/sample-analyzer -e bash /mnt/c/...`
  with `$env:WSL_UTF8="1"`.
- **Rules agreed with the owner:** write nothing inside pack folders except `metadata.json`; everything else goes in
  `J:\Wav\_analysis\`. Review third-party / `trust_remote_code` model code before running it; load PyTorch weights
  with `weights_only=True`. Don't use `sudo` with a password (use `wsl -u root`). Don't change system settings,
  `.wslconfig` or global configs without asking.
- **Tests:** there is no test suite. Check changes on one or two packs (`sa pack ...`, `sa file ...`) and with
  `scripts/check_db.py` after re-indexing; compare `summary` and `review_queue` before/after.
- **Library state (2026-12-14):** 250 packs, 137,365 samples, all through stage 1 and 2 (stage 2 redone with the
  speech probe and singing check); 410k embeddings; 19,531 review items; 11,006 samples with lyrics.

## Known issues and ideas

- MP3 is decoded by libsndfile (mpg123) in both environments. MP3 records have `file.lossy: true` and
  `bit_depth: "lossy"`; encoder padding adds a few ms of leading silence and most encoders low-pass the top end,
  so silence/loop-point/bandwidth values describe the encoding. ID3 tags are not read (an idea: use title/genre).
  Other formats (FLAC, OGG, M4A) are not in `AUDIO_EXT` yet; FLAC/OGG would only need adding there.
- Stage 2 was redone on all 250 packs with the speech probe and the subtitle-credit filter (finished 2026-12-14;
  logs in `E:\Dev\SampleIndex\logs\stage2-redo-*.log`), then on the 40 affected packs again with the singing check
  and two more `CREDITS` phrases (`stage2-redo-20261214-1151.log` and `-1155.log`, 1.7 h). Result: 991 samples in
  30 packs are `variant spoken`; 188 in 21 packs are sung (`category.source` `whisper + clap: sung`: Siren by Veela
  52, all 128 BPM loops again; BestService_SpiritualVoices 39; Vipzone Kate Lesing 29; Vocal Bytes 3 20; Mandy
  Jones 10); no stored lyrics match `whisper.CREDITS` (336 + 48 did before).
- The singing check still calls about 30 speech samples sung, mostly speech over a music bed (VoiceFusions1 18, the
  Star Trek intro in Voice Snippets & FX, Great Speeches CD4 track 01) or shouted (a football fan, a Latin MC). They
  stay `vocal` with their DSP tempo/key instead of `spoken`. Vocal Bytes 3's 40 s tracks mix sung hooks and shouts,
  so either label fits. Requiring steady pitch as well would remove ~18 of them but lose ~5 sung ones (see the
  comment at `SUNG_MIN` in `stage2.py`).
- Sung samples keep stage 1's type: Kate Lesing's phrases are one-shots, as stage 1 decided before the probe.
- Stage 2 speed: Whisper ran ~6x slower when it shared the 8 GB card with the other models, so every other model is
  unloaded before Whisper, Whisper batches 32 clips, and packs that are ≥ 80 % drums get no speech probe. A full
  redo takes ~6 h with this code. Tried and rejected because they were slower or lost real vocals: a Whisper small
  pre-filter (slower than turbo, whose decoder has 4 layers to small's 12, and it missed 10 of 39 non-English vocals
  in BestService_SpiritualVoices) and skipping single drum samples (lost a sung vocal that CLAP took for a clap).
- The probe runs at the end of a pack, after Basic Pitch and ADTOF, so speech still costs their time (166 s of
  Basic Pitch on the speeches pack) and its MIDI is written, then deleted. Probing first would save that.
- Packs analyzed before `MAX_ANALYSIS_S` went from 300 s to 120 s still have 300 s results for long files;
  redoing such a pack changes onset counts, md5 (of the analyzed part), CLAP window etc. for those files.
- One EffNet batch fails in "Ambient Grooves - Bill Laswell" (`ValueError` broadcasting (2,2) vs (1,2); 32
  samples, again in the 2026-12-12 redo), probably an odd channel/patch shape; not investigated.
- Genre from the audio model agrees with genre from names only rarely (1,558 of 22,703 samples that had both);
  SampleIndex prefers the names and filters the model's catch-all styles (`Genre.cs`).
- Stage 1 is CPU-bound (~16 workers); stage 2 is GPU-bound and loads its 5 models lazily per run.
- Ideas: incremental stage 1 for files added to an existing pack (now the whole pack is redone); a proper
  test pack with expected values; use the review queue to tune the category/key rules.
