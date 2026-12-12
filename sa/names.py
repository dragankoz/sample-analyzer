"""Parse BPM, key, root note, loop/one-shot, instrument category and genre hints from
file and folder names, e.g. 'MDH_120_C#min_BassLoop_26.wav' inside '_(WAVs)_Bass_Loops'.

Confidence depends on where a token was found: the filename is the most specific, then the
nearest folder, then folders higher up, then the pack name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .fields import Candidate
from .music import norm_pitch_class

SEP = re.compile(r"[\s_\-\.\(\)\[\]\{\},+&!~'=@]+")

# Confidence by source position.
CONF_FILENAME = 0.85
CONF_FOLDER_NEAR = 0.75
CONF_FOLDER_FAR = 0.6
CONF_PACK = 0.5

CATEGORY_WORDS: dict[str, list[str]] = {
    "kick": ["kick", "kicks", "bd", "bassdrum", "kik", "kck"],
    "snare": ["snare", "snares", "snr", "sd"],
    "clap": ["clap", "claps", "clp"],
    "hihat": ["hat", "hats", "hihat", "hihats", "hh", "hhat", "closedhat", "openhat", "hho", "hhc"],
    "cymbal": ["cymbal", "cymbals", "crash", "crashes", "ride", "rides", "cym", "china", "splash"],
    "tom": ["tom", "toms"],
    "percussion": [
        "perc", "percs", "percussion", "percussions", "shaker", "shakers", "tamb", "tambourine", "tambourines",
        "conga", "congas", "bongo", "bongos", "rim", "rims", "rimshot", "rimshots", "cowbell", "clave", "claves",
        "woodblock", "snap", "snaps", "fingersnap", "triangle", "cabasa", "guiro", "timbale", "timbales", "djembe",
        "tabla", "cajon", "agogo",
    ],
    "drums": ["drums", "drum", "beat", "beats", "groove", "grooves", "break", "breaks", "breakbeat", "top", "tops",
              "fill", "fills", "drumloop", "drumloops"],
    "bass": ["bass", "basses", "bassline", "basslines", "sub", "subs", "808", "808s", "reese", "subbass"],
    "lead": ["lead", "leads"],
    "pad": ["pad", "pads"],
    "pluck": ["pluck", "plucks"],
    "chord": ["chord", "chords", "stab", "stabs"],
    "keys": ["keys", "rhodes", "ep", "epiano", "wurli", "wurlitzer", "organ", "organs", "clav", "clavinet"],
    "piano": ["piano", "pianos"],
    "guitar": ["guitar", "guitars", "gtr", "gtrs"],
    "strings": ["string", "strings", "violin", "violins", "viola", "cello", "cellos", "orchestra", "orchestral"],
    "brass": ["brass", "horn", "horns", "trumpet", "trumpets", "trombone", "sax", "saxophone"],
    "woodwind": ["flute", "flutes", "clarinet", "oboe", "woodwind", "woodwinds", "panflute"],
    "mallet": ["bell", "bells", "mallet", "mallets", "marimba", "kalimba", "vibraphone", "vibes", "glock",
               "glockenspiel", "xylophone", "celesta", "musicbox"],
    "arp": ["arp", "arps", "arpeggio", "arpeggios"],
    "synth": ["synth", "synths"],
    "melodic": ["music", "melody", "melodies", "melodic", "hook", "hooks", "riff", "riffs", "motif", "instrument"],
    "vocal": ["vocal", "vocals", "vox", "voice", "voices", "acapella", "acapellas", "acappella", "chant", "chants",
              "choir", "phrase", "phrases", "adlib", "adlibs", "spoken", "vocoder", "chop", "chops", "verse", "chorus"],
    "riser": ["riser", "risers", "uplifter", "uplifters", "rise", "rises", "buildup", "buildups"],
    "downlifter": ["downlifter", "downlifters", "downer", "downers"],
    "impact": ["impact", "impacts", "boom", "booms", "slam", "slams"],
    "sweep": ["sweep", "sweeps", "whoosh", "whooshes", "swoosh", "swooshes", "swell", "swells", "transition", "transitions"],
    "atmosphere": ["atmos", "atmosphere", "atmospheres", "ambience", "ambiences", "drone", "drones", "texture",
                   "textures", "soundscape", "soundscapes", "pad_atmos"],
    "foley": ["foley", "water", "rain", "nature", "field", "fieldrecording"],
    "fx": ["fx", "sfx", "effect", "effects", "noise", "noises", "glitch", "glitches", "crunch", "reverse", "reversed"],
}

# Multi-word phrases checked before single words: (words, category, variant)
PHRASES: list[tuple[tuple[str, ...], str, str | None]] = [
    (("bass", "drum"), "kick", None),
    (("hi", "hat"), "hihat", None),
    (("hi", "hats"), "hihat", None),
    (("open", "hat"), "hihat", "open"),
    (("open", "hats"), "hihat", "open"),
    (("closed", "hat"), "hihat", "closed"),
    (("closed", "hats"), "hihat", "closed"),
    (("drum", "loop"), "drums", None),
    (("drum", "loops"), "drums", None),
    (("top", "loop"), "drums", None),
    (("top", "loops"), "drums", None),
    (("sub", "bass"), "bass", "sub"),
    (("vocal", "chop"), "vocal", "chop"),
    (("vocal", "chops"), "vocal", "chop"),
    (("music", "box"), "mallet", None),
    (("electric", "piano"), "keys", None),
    (("field", "recording"), "foley", None),
    (("white", "noise"), "fx", None),
]

# When several categories appear in one name, the more specific one wins (earlier = more specific).
SPECIFICITY = [
    "kick", "snare", "clap", "hihat", "cymbal", "tom", "percussion", "vocal", "riser", "downlifter", "impact",
    "sweep", "piano", "guitar", "strings", "brass", "woodwind", "mallet", "keys", "pluck", "pad", "lead", "chord",
    "arp", "bass", "atmosphere", "foley", "drums", "synth", "fx", "melodic",
]

FAMILY = {
    **{c: "drums" for c in ["kick", "snare", "clap", "hihat", "cymbal", "tom", "percussion", "drums"]},
    "bass": "bass",
    **{c: "melodic" for c in ["lead", "pad", "pluck", "chord", "keys", "piano", "guitar", "strings", "brass",
                               "woodwind", "mallet", "arp", "synth", "melodic"]},
    "vocal": "vocal",
    **{c: "fx" for c in ["riser", "downlifter", "impact", "sweep", "atmosphere", "foley", "fx"]},
}

GENRES: dict[str, list[str]] = {
    "deep house": ["deep house"], "tech house": ["tech house"], "progressive house": ["progressive house"],
    "melodic techno": ["melodic techno"], "afro house": ["afro house", "afro"], "bass house": ["bass house"],
    "future house": ["future house"], "tropical house": ["tropical house"], "organic house": ["organic house"],
    "house": ["house"], "techno": ["techno"], "minimal": ["minimal"], "trance": ["trance"], "psytrance": ["psytrance", "psy trance"],
    "drum and bass": ["drum and bass", "drum n bass", "drum & bass", "dnb", "d&b"], "jungle": ["jungle"],
    "dubstep": ["dubstep"], "trap": ["trap"], "hip hop": ["hip hop", "hiphop", "boom bap", "boombap"],
    "lofi": ["lofi", "lo fi"], "uk garage": ["uk garage", "garage", "ukg", "2step", "2 step"], "amapiano": ["amapiano"],
    "edm": ["edm"], "big room": ["big room", "bigroom"], "future bass": ["future bass"], "synthwave": ["synthwave", "retrowave"],
    "ambient": ["ambient"], "cinematic": ["cinematic", "trailer", "film score"], "pop": ["pop"], "r&b": ["rnb", "r&b", "r and b"],
    "soul": ["soul"], "reggaeton": ["reggaeton"], "disco": ["disco", "nu disco", "nudisco"], "funk": ["funk"], "jazz": ["jazz"],
    "rock": ["rock"], "breakbeat": ["breakbeat", "breaks"], "electro": ["electro"], "drill": ["drill"], "phonk": ["phonk"],
    "hardstyle": ["hardstyle"], "reggae": ["reggae"], "dub": ["dub"], "latin": ["latin"], "chillout": ["chillout", "chill out"],
    "downtempo": ["downtempo"], "industrial": ["industrial"], "idm": ["idm"], "world": ["world", "ethnic"],
    "orchestral": ["orchestral"],
}

ONE_SHOT_WORDS = {"oneshot", "oneshots", "shot", "shots", "hit", "hits", "single", "singles", "oneshts"}
LOOP_WORDS = {"loop", "loops", "looped"}
LOOP_HINT_WORDS = {"fill", "fills", "construction", "stem", "stems", "groove", "grooves", "break", "breaks"}
NOT_BPM_PREFIX = {"kit", "vol", "volume", "part", "pt", "no", "nr", "num", "take", "v", "version", "track", "song", "ep", "lp", "cd", "disc"}

# No bare uppercase "M" for major: "FM", "AM", "DM" in names are synth/radio terms far more often than keys.
KEY_SEG = re.compile(r"^([A-G])([#b♯♭]?)(maj|major|Maj|Major|MAJ|min|minor|Min|Minor|MIN|m|mi|mj)$")
NOTE_SEG = re.compile(r"^([A-G])([#b♯♭]?)(-?[0-8])?$")
MODE_WORDS = {"min": "minor", "minor": "minor", "m": "minor", "mi": "minor", "maj": "major", "major": "major", "mj": "major"}
BPM_UNIT = re.compile(r"^(\d{2,3}(?:\.\d{1,2})?)bpm$", re.I)
BPM_UNIT_PRE = re.compile(r"^bpm(\d{2,3})$", re.I)


def _words(seg: str) -> list[str]:
    """Split a name segment into lowercase words: 'BassLoop26' -> ['bass', 'loop', '26']."""
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", seg)
    s = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", s)
    return [w.lower() for w in s.split() if w]


def _mode(token: str) -> str | None:
    if token == "M":  # "F M" / "FM" is FM synthesis far more often than F major
        return None
    return MODE_WORDS.get(token.lower())


@dataclass
class NameInfo:
    bpm: list[Candidate] = field(default_factory=list)
    key: list[Candidate] = field(default_factory=list)
    note: list[Candidate] = field(default_factory=list)
    type: list[Candidate] = field(default_factory=list)
    category: list[Candidate] = field(default_factory=list)
    variant: list[Candidate] = field(default_factory=list)
    genre: list[Candidate] = field(default_factory=list)
    tokens: dict[str, list[str]] = field(default_factory=dict)


def _scan_segment_list(segs: list[str], conf: float, source: str, info: NameInfo, is_filename: bool) -> None:
    n = len(segs)
    for i, seg in enumerate(segs):
        if not seg:
            continue
        low = seg.lower()
        prev = segs[i - 1].lower() if i > 0 else ""
        nxt = segs[i + 1] if i + 1 < n else ""

        # --- BPM ---
        m = BPM_UNIT.match(seg) or BPM_UNIT_PRE.match(seg)
        if m:
            v = float(m.group(1))
            if 40 <= v <= 250:
                info.bpm.append(Candidate(v, min(0.95, conf + 0.1), source))
            continue
        if seg.isdigit() and 2 <= len(seg) <= 3:
            v = float(seg)
            if nxt.lower() == "bpm" and 40 <= v <= 250:
                info.bpm.append(Candidate(v, min(0.95, conf + 0.1), source))
                continue
            if 60 <= v <= 200 and prev not in NOT_BPM_PREFIX:
                last = i == n - 1
                # A trailing number is usually an index ('Kick_100'), so trust it less.
                info.bpm.append(Candidate(v, conf * (0.5 if last else 0.82), source))
            continue

        # --- key: 'C#min', 'Am', 'Bbmaj', or 'C' + 'minor' ---
        km = KEY_SEG.match(seg)
        if km:
            pc = norm_pitch_class(km.group(1) + km.group(2))
            mode = _mode(km.group(3))
            if pc and mode:
                info.key.append(Candidate(f"{pc} {mode}", conf, source))
                continue
        nm = NOTE_SEG.match(seg)
        if nm:
            pc = norm_pitch_class(nm.group(1) + nm.group(2))
            nxt_mode = _mode(nxt) if nxt else None
            if pc and nxt_mode and not nm.group(3):
                info.key.append(Candidate(f"{pc} {nxt_mode}", conf, source))
                continue
            if pc:
                octave = nm.group(3)
                # A bare letter ('Kick_A') is often a variation label, so trust it less, unless it sits
                # before an index number ('Kick_F_13'), which is how note labels are usually written.
                bare = 0.65 if nxt.isdigit() else 0.5
                c = conf * (0.85 if octave else (0.78 if nm.group(2) else bare))
                val = {"pc": pc, "octave": int(octave) if octave else None}
                info.note.append(Candidate(val, c, source))
                continue
        if low == "key" and nxt:
            km2 = KEY_SEG.match(nxt)
            if km2:
                pc = norm_pitch_class(km2.group(1) + km2.group(2))
                mode = _mode(km2.group(3))
                if pc and mode:
                    info.key.append(Candidate(f"{pc} {mode}", min(0.95, conf + 0.1), source))


def _scan_words(words: list[str], conf: float, source: str, info: NameInfo) -> None:
    found: list[tuple[str, str | None]] = []
    used = set()
    for j in range(len(words) - 1):
        for phrase, cat, variant in PHRASES:
            k = len(phrase)
            if tuple(words[j:j + k]) == phrase:
                found.append((cat, variant))
                used.update(range(j, j + k))
    joined = set(words)
    for j, w in enumerate(words):
        if j in used:
            continue
        for cat, ws in CATEGORY_WORDS.items():
            if w in ws:
                variant = None
                if cat == "hihat":
                    if "open" in joined or w in ("oh", "hho", "openhat"):
                        variant = "open"
                    elif "closed" in joined or "closed" in w or w in ("ch", "hhc", "closedhat"):
                        variant = "closed"
                found.append((cat, variant))
    if found:
        found.sort(key=lambda cv: SPECIFICITY.index(cv[0]) if cv[0] in SPECIFICITY else 99)
        cat, variant = found[0]
        info.category.append(Candidate(cat, conf, source))
        if variant:
            info.variant.append(Candidate(variant, conf, source))
        # 'Drum Loop' with a more specific word ('Kick Loop') keeps the specific one; that's handled by sort.

    # loop / one-shot
    bigrams = {" ".join(words[j:j + 2]) for j in range(len(words) - 1)}
    if joined & LOOP_WORDS:
        info.type.append(Candidate("loop", conf, source))
    elif "one shot" in bigrams or "one shots" in bigrams or joined & ONE_SHOT_WORDS:
        info.type.append(Candidate("one-shot", conf, source))
    elif joined & LOOP_HINT_WORDS:
        info.type.append(Candidate("loop", conf * 0.7, source))


def _genres(text: str, conf: float, source: str, info: NameInfo) -> None:
    t = " " + re.sub(r"[^a-z0-9&]+", " ", text.lower()) + " "
    hits = []
    for genre, phrases in GENRES.items():
        for p in phrases:
            if f" {p} " in t:
                hits.append((len(p), genre))
                break
    hits.sort(reverse=True)
    seen = set()
    for _, g in hits:
        # 'deep house' already covers 'house'
        if any(g in s for s in seen):
            continue
        seen.add(g)
        info.genre.append(Candidate(g, conf, source))


def parse_names(rel_parts: list[str]) -> NameInfo:
    """rel_parts = [pack, folder1, ..., filename]."""
    info = NameInfo()
    filename = rel_parts[-1]
    stem = re.sub(r"\.(wav|wave|aif|aiff|aifc|rx2|rex)$", "", filename, flags=re.I)
    folders = rel_parts[:-1]

    sources: list[tuple[str, float, str, bool]] = [(stem, CONF_FILENAME, "filename", True)]
    for depth, folder in enumerate(reversed(folders)):
        is_pack = depth == len(folders) - 1
        if is_pack:
            conf, label = CONF_PACK, "pack_name"
        elif depth == 0:
            conf, label = CONF_FOLDER_NEAR, f"folder:{folder}"
        else:
            conf, label = CONF_FOLDER_FAR, f"folder:{folder}"
        sources.append((folder, conf, label, False))

    for text, conf, label, is_file in sources:
        segs = [s for s in SEP.split(text) if s]
        _scan_segment_list(segs, conf, label, info, is_file)
        words: list[str] = []
        for s in segs:
            words.extend(_words(s))
        info.tokens[label] = words
        _scan_words(words, conf, label, info)
        _genres(text, conf, label, info)
    return info
