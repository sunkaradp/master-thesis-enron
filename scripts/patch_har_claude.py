from pathlib import Path
p = Path("scripts/har.py")
s = p.read_text(encoding="utf-8")
reps = [
    ('from openai import OpenAI', 'import anthropic'),
    ('self.client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com", max_retries=10)', 'self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=10)'),
    ('model = MODELS[role]', 'model = "claude-sonnet-5-5"'),
    ('r = self.client.chat.completions.create(', 'r = self.client.messages.create('),
    ('model=model, max_tokens=max_tokens, temperature=0,', 'model=model, max_tokens=max_tokens,'),
    ('text = (r.choices[0].message.content or "").strip()', 'text = "".join(b.text for b in r.content if b.type == "text").strip()'),
    ('self.tokens_in += r.usage.prompt_tokens', 'self.tokens_in += r.usage.input_tokens'),
    ('self.tokens_out += r.usage.completion_tokens', 'self.tokens_out += r.usage.output_tokens'),
]
for old, new in reps:
    assert s.count(old) == 1, "not found exactly once: " + old
    s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("patched")
