from pathlib import Path
p = Path("scripts/har.py")
s = p.read_text(encoding="utf-8")
reps = [
    ("Build a short project wiki", "Build a detailed project wiki"),
    ("Maximum 3000 words", "Maximum 8000 words"),
    ("max_tokens=6000", "max_tokens=12000"),
]
for old, new in reps:
    assert s.count(old) == 1, "not found exactly once: " + old
    s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("wiki size raised")
