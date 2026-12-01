import sys, json
sys.path.insert(0, "scripts")
import har
files = sorted(har.CACHE.glob("*.json"), key=lambda f: f.stat().st_mtime)
by = {}
for f in files:
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("model") == "claude-sonnet-5-5":
        by.setdefault(d["role"], []).append(d)
for role in ["question", "wiki", "reader", "judge"]:
    items = by.get(role, [])
    print("=====", role, len(items))
    for d in items[-4:]:
        print(repr(d["text"][:500]))
        print("--")
