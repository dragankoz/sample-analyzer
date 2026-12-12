"""Sanity-check the SQLite index with the kinds of queries an MCP server would run."""

import sqlite3
import sys

import numpy as np

db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro&immutable=1", uri=True)
q = lambda sql, *a: db.execute(sql, a).fetchall()  # noqa: E731

print("library:", dict(q("SELECT key, value FROM library WHERE key IN ('root','built','packs_indexed')")))
print("tables:", [r[0] for r in q("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'samples_fts_%'")])
print("\ntype x role:", q("SELECT type, role, COUNT(*) FROM samples GROUP BY 1, 2 ORDER BY 3 DESC"))

print("\n1) bass loops in A minor or its relative C major, 120 BPM:")
for r in q("""SELECT filename, key, ROUND(key_conf,2), bars, ROUND(lufs,1) FROM samples
              WHERE role='bass' AND type='loop' AND key IN ('A minor','C major') AND bpm BETWEEN 118 AND 122 LIMIT 5"""):
    print("  ", r)

print("\n2) punchy kicks tuned to F or G (root note, cents):")
for r in q("""SELECT filename, root_note, root_cents, ROUND(root_conf,2), ROUND(attack_ms,1), ROUND(decay_ms) FROM samples
              WHERE category='kick' AND root_pc IN ('F','G') ORDER BY decay_ms LIMIT 5"""):
    print("  ", r)

print("\n3) full-text search 'piano Amin':")
for r in q("""SELECT s.filename, s.key, s.category FROM samples_fts f JOIN samples s ON s.id=f.id
              WHERE samples_fts MATCH 'piano AND (Amin OR "A minor")' LIMIT 5"""):
    print("  ", r)

print("\n4) per-field confidence/source via JSON:")
for r in q("""SELECT filename, json_extract(json,'$.metadata.category.source'), json_extract(json,'$.ml.clap_category_top3.value[0].category'),
              json_extract(json,'$.metadata.bpm.confirmed_by') FROM samples WHERE type='loop' LIMIT 3"""):
    print("  ", r)

print("\n5) review queue by field:", q("SELECT field, COUNT(*) FROM review GROUP BY 1 ORDER BY 2 DESC"))
print("6) MIDI files:", q("SELECT COUNT(*), SUM(sample_id IS NOT NULL) FROM midi_files"),
      " loops with MIDI:", q("SELECT COUNT(*) FROM samples WHERE midi_path IS NOT NULL"))
print("   MIDI key vs decided key:", q("""SELECT s.filename, s.key, m.key, ROUND(m.key_conf,2) FROM midi_files m JOIN samples s ON s.id=m.sample_id LIMIT 4"""))
print("7) duplicates:", q("SELECT how, COUNT(*) FROM duplicates GROUP BY 1"))

print("\n8) sounds most similar to a kick (CLAP cosine):")
rows = q("SELECT e.sample_id, s.filename, e.vector FROM embeddings e JOIN samples s ON s.id=e.sample_id WHERE e.model='clap'")
ids = [r[1] for r in rows]
M = np.stack([np.frombuffer(r[2], dtype=np.float16).astype(np.float32) for r in rows])
i = next(k for k, n in enumerate(ids) if "Kick" in n)
sims = M @ M[i]
for j in np.argsort(-sims)[:6]:
    print(f"   {sims[j]:.3f}  {ids[j]}")
