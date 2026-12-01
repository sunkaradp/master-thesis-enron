from pathlib import Path
p = Path("scripts/har.py")
s = p.read_text(encoding="utf-8")
old = 'thinking={"type": "disabled"}'
new = 'thinking={"type": "between_tools"}'
assert s.count(old) == 1, "line not found exactly once"
p.write_text(s.replace(old, new), encoding="utf-8")
print("thinking set to between_tools")
