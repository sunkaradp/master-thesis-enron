import sys, random, sqlite3, argparse
import pandas as pd
sys.path.insert(0, "scripts")
import har

print("=== WIKI PROMPT TEMPLATE (start) ===")
print(har.PROMPTS["wiki"][:1500])

class Spy(har.LLM):
    def __call__(self, role, prompt, max_tokens=1024):
        if role == "wiki":
            r = self.client.messages.create(model="claude-sonnet-5-5", max_tokens=16000,
                messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in r.content if b.type == "text").strip()
            print("=== WIKI CALL ===")
            print("stop_reason:", r.stop_reason, "| in tokens:", r.usage.input_tokens, "| out tokens:", r.usage.output_tokens)
            print("block types:", [b.type for b in r.content], "| chars:", len(text))
            return text
        return super().__call__(role, prompt, max_tokens)

preds = pd.read_csv("data/predictions.csv", dtype=str)
g = preds[(preds.method == "llm") & (preds.project == "sun_devil_hyatt")]
con = sqlite3.connect(har.DB)
emails = har.load_emails(con, set(g.message_id))
args = argparse.Namespace(max_heldout=10, max_wiki_emails=120, max_body=1500)
rng = random.Random("42|llm|sun_devil_hyatt|0")
print(har.score_set(Spy(False), list(emails.values()), rng, args))
