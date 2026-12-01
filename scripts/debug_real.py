import sys, json, random, sqlite3, argparse
from pathlib import Path
import pandas as pd

p = Path("scripts/har.py")
s = p.read_text(encoding="utf-8")
old = "given=given), max_tokens=5)"
if old in s:
    p.write_text(s.replace(old, "given=given), max_tokens=20)"), encoding="utf-8")
    print("judge max_tokens fixed")

sys.path.insert(0, "scripts")
import har

n = 0
for f in har.CACHE.glob("*.json"):
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("model") == "claude-sonnet-5-5" and (d["role"] == "judge" or not d["text"].strip()):
        f.unlink()
        n += 1
print("evicted", n)

class Spy(har.LLM):
    def __call__(self, role, prompt, max_tokens=1024):
        t = super().__call__(role, prompt, max_tokens)
        if role == "wiki":
            print("WIKI chars:", len(t))
        if role == "judge":
            print("-----")
            print(prompt[-450:])
            print("VERDICT:", repr(t))
        return t

preds = pd.read_csv("data/predictions.csv", dtype=str)
g = preds[(preds.method == "llm") & (preds.project == "sun_devil_hyatt")]
con = sqlite3.connect(har.DB)
emails = har.load_emails(con, set(g.message_id))
args = argparse.Namespace(max_heldout=10, max_wiki_emails=120, max_body=1500)
rng = random.Random("42|llm|sun_devil_hyatt|0")
print("emails in set:", len(emails))
print(har.score_set(Spy(False), list(emails.values()), rng, args))
