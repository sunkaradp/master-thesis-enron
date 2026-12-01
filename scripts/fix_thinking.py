from pathlib import Path
import json, sys
p = Path("scripts/har.py")
s = p.read_text(encoding="utf-8")
old = 'model=model, max_tokens=max_tokens,'
new = 'model=model, max_tokens=max_tokens, thinking={"type": "disabled"},'
assert s.count(old) == 1, "line not found exactly once"
p.write_text(s.replace(old, new), encoding="utf-8")
print("thinking disabled")
sys.path.insert(0, "scripts")
import har
n = 0
for f in har.CACHE.glob("*.json"):
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("model") == "claude-sonnet-5-5" and d["role"] != "question":
        f.unlink()
        n += 1
print("evicted", n)
