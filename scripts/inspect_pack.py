"""Print a digest of a pack's metadata.json: summary, review reasons, per-folder decisions."""

import json
import re
import sys
from collections import Counter, defaultdict

d = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps(d["summary"], indent=1))
rq = d["review_queue"]
print(f"\nreview items: {len(rq)}")
by_field = Counter(r["field"] for r in rq)
print(by_field)


def pattern(reason: str) -> str:
    reason = re.sub(r"'[^']*'", "'X'", reason)
    reason = re.sub(r"\d+(\.\d+)?", "N", reason)
    reason = re.sub(r"folder:\S+", "folder", reason)
    return reason[:140]


pat = Counter((r["field"], pattern(r["reason"])) for r in rq)
for (f, p), n in pat.most_common(25):
    print(f"  {n:4d}  {f}: {p}")

print("\nexamples per field:")
seen = Counter()
for r in rq:
    if seen[r["field"]] < 6:
        seen[r["field"]] += 1
        print(f"  [{r['field']}] {r['path'].split(chr(92), 1)[1]}\n      {r['reason'][:220]}")

print("\nper folder: type / category / bpm / key")
fold = defaultdict(list)
for s in d["samples"]:
    fold[s["folder"].split("\\", 1)[1] if "\\" in s["folder"] else "."].append(s)
for f, ss in sorted(fold.items()):
    def c(sec, key):
        return Counter(str(s.get(sec, {}).get(key, {}).get("value")) for s in ss).most_common(4)
    print(f"\n  {f}  ({len(ss)})")
    print("    type:", c("metadata", "type"), " category:", c("metadata", "category"))
    print("    bpm:", c("metadata", "bpm"), " key:", c("pitch", "key"))
    rn = Counter((s.get("pitch", {}).get("root_note", {}).get("value") or {}).get("pc") for s in ss).most_common(5)
    print("    root:", rn, " bars:", c("loop", "bar_count"))
errs = [s for s in d["samples"] if s.get("error")]
for s in errs[:5]:
    print("ERROR", s["path"], s["error"])
