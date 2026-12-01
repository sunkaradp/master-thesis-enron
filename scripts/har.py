"""Held-out answer rate (HAR) for extracted project email sets.

For every (method, project) set in data/predictions.csv and for random sets of the
same size from the same mailbox and time window:
  1. split the set by thread, 1/5 held out
  2. frozen question model writes 3 QA pairs per held-out email (cached per email)
  3. wiki builder writes a small wiki from the other 4/5
  4. reader answers each question from the wiki only
  5. judge marks each answer correct / incorrect
HAR = correct / all questions. Every LLM call is cached in data/cache/har/.

--questions set (default, old behaviour): questions come from the set being scored,
    so a polluted set also gets questions about its foreign emails. HAR then measures
    how coherent a set is, not how much of the real project it covers.
--questions gold: one fixed question bank per (project, run). Held-out threads are
    taken from the gold set (data/gold.csv), questions are written from them and kept
    only if the answer also appears in the remaining gold emails. Every method, its
    random set and every degradation level answer the SAME questions. Emails from the
    held-out threads are removed from every set before its wiki is built.

Run from the repo root:
  python scripts/har.py --dry-run                      # test without API calls
  python scripts/har.py --projects sun_devil_hyatt     # real run, needs ANTHROPIC_API_KEY
  python scripts/har.py --degrade --projects sun_devil_hyatt   # degradation test on the folder set
  python scripts/har.py --degrade --questions gold --projects sun_devil_hyatt --runs 5
"""
import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
from pathlib import Path

import pandas as pd

DB = Path("data/processed/enron.db")
CACHE = Path("data/cache/har")

# One model for every role (question, wiki, reader, judge, describe, assign).
# deepseek-chat was used from 16.10.2026; claude-sonnet-5-5 from 17.11.2026.
# The model name is part of every cache key, so results of the two never mix.
MODEL = "claude-sonnet-5-5"
MODELS = {role: MODEL for role in ("question", "wiki", "reader", "judge", "describe", "assign")}

PROJECT_PAGE = (
    "A project is a shared undertaking with a stable group of people and a limited "
    "time span. Every page of this wiki must say how it relates to the project."
)

PROMPTS = {
    "question": (
        "Here is one email from a company email archive.\n\n{email}\n\n"
        "Write exactly 3 questions about facts in this email that matter for the project as a whole "
        "and are likely discussed in other project emails too (people and their roles, companies, "
        "decisions, deadlines, amounts, status). Skip one-off details such as phone numbers, "
        "meeting rooms or greetings (for example who decided "
        "something, when it happened, which amount, which decision). Each question must "
        "make sense without seeing the email, so name the topic in the question. "
        'The answer must be short: a name, company, date, amount or at most 8 words. Answer with JSON only: [{{"q": "...", "a": "..."}}, ...]'
    ),
    "wiki": (
        "Build a detailed project wiki from these emails. Start with a page 'Project' "
        "(definition: {project_page}). Then add pages for people, decisions, dates, "
        "amounts and open issues. Keep facts exact (names, dates, numbers). "
        "Maximum 8000 words. Markdown only.\n\nEMAILS:\n\n{emails}"
    ),
    "reader": (
        "Answer the question using ONLY this wiki. If the wiki does not contain the "
        "answer, reply exactly: NOT IN WIKI.\n\nWIKI:\n{wiki}\n\nQUESTION: {q}\n\nANSWER:"
    ),
    "judge": (
        "Question: {q}\nReference answer: {a}\nGiven answer: {given}\n\n"
        "Is the given answer correct? Small wording differences are fine, a missing or "
        "wrong fact is not. Reply with one word: CORRECT or INCORRECT."
    ),
}


from concurrent.futures import ThreadPoolExecutor


class LLM:
    def __init__(self, dry_run):
        self.dry_run = dry_run
        self.calls = self.cached = 0
        self.tokens_in = self.tokens_out = 0
        if not dry_run:
            import os
            import anthropic
            self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=10)

    def __call__(self, role, prompt, max_tokens=1024):
        model = MODELS.get(role, MODEL)
        key = hashlib.sha256(f"{role}|{model}|{prompt}".encode()).hexdigest()
        path = CACHE / ("dry" if self.dry_run else "") / f"{key}.json"
        if path.exists():
            try:
                text = json.loads(path.read_text(encoding="utf-8"))["text"]
                self.cached += 1
                return text
            except (json.JSONDecodeError, KeyError):
                pass  # half-written by another thread: treat as a cache miss
        if self.dry_run:
            text = fake_answer(role, prompt)
        else:
            r = self.client.messages.create(
                model=model, max_tokens=max_tokens, thinking={"type": "between_tools"},
                messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in r.content if b.type == "text").strip()
            self.tokens_in += r.usage.input_tokens
            self.tokens_out += r.usage.output_tokens
        self.calls += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"role": role, "model": model, "text": text}), encoding="utf-8")
        os.replace(tmp, path)  # atomic, so parallel threads never read a half-written file
        return text


def fake_answer(role, prompt):
    if role == "describe":
        return "Project description: " + " ".join(re.findall(r"[A-Za-z]{6,}", prompt)[:40])
    if role == "assign":
        desc, email = prompt.split("EMAIL:", 1) if "EMAIL:" in prompt else (prompt, "")
        shared = set(re.findall(r"[a-z]{6,}", desc.lower())) & set(re.findall(r"[a-z]{6,}", email.lower()))
        return "YES" if len(shared) >= 3 else "NO"
    if role == "question":
        email = prompt.split("\n\nWrite exactly", 1)[0]  # words from the email, not the instructions
        words = re.findall(r"[A-Za-z]{6,}", email)[-3:] or ["nothing"]
        return json.dumps([{"q": f"What about {w}?", "a": w} for w in words])
    if role == "wiki":
        return "# Project\n" + prompt[-3000:]
    if role == "reader":
        q = re.search(r"QUESTION: What about (\w+)\?", prompt)
        return q.group(1) if q and q.group(1) in prompt.split("QUESTION:")[0] else "NOT IN WIKI"
    a = re.search(r"Reference answer: (.*)\nGiven answer: (.*)\n", prompt)
    return "CORRECT" if a and a.group(1).strip() == a.group(2).strip() else "INCORRECT"


def thread_key(subject):
    s = (subject or "").lower()
    while True:
        t = re.sub(r"^\s*(re|fw|fwd|aw|wg)\s*:\s*", "", s)
        if t == s:
            return re.sub(r"\s+", " ", s).strip() or "(no subject)"
        s = t


def load_emails(con, mids):
    rows = {}
    mids = list(mids)
    for i in range(0, len(mids), 900):  # SQLite limit on query parameters
        chunk = mids[i:i + 900]
        for mid, date, sender, to, subject, body in con.execute(
                f"SELECT message_id, date_utc, sender, recipients_to, subject, body FROM emails "
                f"WHERE message_id IN ({','.join('?' * len(chunk))}) ORDER BY date_utc", chunk):
            rows.setdefault(mid, dict(mid=mid, date=date or "", sender=sender or "", to=to or "",
                                      subject=subject or "", body=body or ""))
    return rows


def fmt(e, max_body):
    return (f"Date: {e['date'][:10]}\nFrom: {e['sender']}\nTo: {e['to'][:200]}\n"
            f"Subject: {e['subject']}\n\n{e['body'][:max_body]}")


def split_threads(emails, rng):
    threads = {}
    for e in emails:
        threads.setdefault(thread_key(e["subject"]), []).append(e)
    keys = sorted(threads)
    rng.shuffle(keys)
    n_out = max(1, round(len(keys) / 5)) if len(keys) > 1 else 0
    held = [e for k in keys[:n_out] for e in threads[k]]
    build = [e for k in keys[n_out:] for e in threads[k]]
    return build, held


def parse_qa(text):
    m = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    return [(i["q"], i["a"]) for i in items if isinstance(i, dict) and i.get("q") and i.get("a")][:3]


def norm(text):
    return " ".join(re.findall(r"[a-z0-9$]+", str(text).lower()))


def ask_questions(llm, held):
    qa = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for items in ex.map(lambda e: parse_qa(llm("question", PROMPTS["question"].format(email=fmt(e, 3000)))), held):
            qa += items
    return qa


def answerable(qa, build, args):
    """Keep a question only if its answer appears in the build emails (answerability filter)."""
    build_text = norm(" ".join(fmt(e, args.max_body) for e in build))
    return [(q, a) for q, a in qa if norm(a) and norm(a) in build_text]


def wiki_answer(llm, build, qa, args):
    """Build the wiki from `build` and return the number of correctly answered questions."""
    wiki = llm("wiki", PROMPTS["wiki"].format(
        project_page=PROJECT_PAGE,
        emails="\n\n---\n\n".join(fmt(e, args.max_body) for e in build)), max_tokens=12000)

    def answer_and_judge(item):
        q, a = item
        given = llm("reader", PROMPTS["reader"].format(wiki=wiki, q=q), max_tokens=200)
        verdict = llm("judge", PROMPTS["judge"].format(q=q, a=a, given=given), max_tokens=20)
        return verdict.strip().upper().startswith("CORRECT")

    with ThreadPoolExecutor(max_workers=4) as ex:
        return sum(ex.map(answer_and_judge, qa))


def score_set(llm, emails, rng, args):
    """--questions set: questions come from the set itself."""
    build, held = split_threads(emails, rng)
    if not build or not held:
        return None
    held = rng.sample(held, min(len(held), args.max_heldout))
    build = sorted(rng.sample(build, min(len(build), args.max_wiki_emails)), key=lambda e: e["date"])

    qa = ask_questions(llm, held)
    if not qa:
        return None
    n_raw = len(qa)
    qa = answerable(qa, build, args)
    if not qa:
        return None

    correct = wiki_answer(llm, build, qa, args)
    return dict(n_wiki_emails=len(build), n_heldout=len(held), n_questions_raw=n_raw, n_questions=len(qa),
                n_correct=correct, har=correct / len(qa))


def question_bank(llm, gold_emails, rng, args):
    """--questions gold: fixed questions for one (project, run), shared by every set.

    Held-out threads come from the gold set. A question is kept only if its answer
    also appears in the remaining gold emails, so it is answerable from real project
    emails and does not depend on the set being scored.
    """
    build, held = split_threads(gold_emails, rng)
    if not build or not held:
        return None
    held_keys = {thread_key(e["subject"]) for e in held}
    held_ids = {e["mid"] for e in held}
    asked = rng.sample(held, min(len(held), args.max_heldout))
    qa = ask_questions(llm, asked)
    n_raw = len(qa)
    qa = answerable(qa, build, args)
    if not qa:
        return None
    return dict(qa=qa, n_raw=n_raw, n_heldout=len(asked), held_ids=held_ids, held_keys=held_keys,
                build_ids=sorted(e["mid"] for e in build))


def score_with_bank(llm, emails, bank, rng, args):
    """--questions gold: build the wiki from the set without the held-out threads, answer the bank."""
    build = [e for e in emails
             if e["mid"] not in bank["held_ids"] and thread_key(e["subject"]) not in bank["held_keys"]]
    if not build:
        return None
    build = sorted(rng.sample(build, min(len(build), args.max_wiki_emails)), key=lambda e: e["date"])
    correct = wiki_answer(llm, build, bank["qa"], args)
    return dict(n_wiki_emails=len(build), n_heldout=bank["n_heldout"], n_questions_raw=bank["n_raw"],
                n_questions=len(bank["qa"]), n_correct=correct, har=correct / len(bank["qa"]))


def load_gold(con, args):
    gold = pd.read_csv(args.gold, dtype=str)
    return {p: load_emails(con, set(g.message_id)) for p, g in gold.groupby("project")}


def get_bank(cache, llm, gold, project, run, args):
    """One bank per (project, run); the seed does not depend on method or degradation level."""
    if (project, run) not in cache:
        emails = gold.get(project)
        cache[(project, run)] = (question_bank(llm, list(emails.values()),
                                               random.Random(f"{args.seed}|bank|{project}|{run}"), args)
                                 if emails and len(emails) >= 10 else None)
        b = cache[(project, run)]
        print(f"bank {project} run {run}: " + (f"{len(b['qa'])} questions ({b['n_raw']} before filter)"
                                               if b else "none (gold set too small or no answerable questions)"))
    return cache[(project, run)]


def random_set(con, mailbox, size, date_min, date_max, rng):
    pool = sorted({r[0] for r in con.execute(
        "SELECT message_id FROM emails WHERE mailbox=? AND date_utc BETWEEN ? AND ?",
        (mailbox, date_min, date_max)) if r[0]})
    return set(rng.sample(pool, min(size, len(pool))))


def degrade(con, llm, args):
    """Replace 0/10/25/50% of a reference set with foreign emails. HAR should drop step by step."""
    gold = pd.read_csv(args.gold, dtype=str)
    if args.projects:
        gold = gold[gold.project.isin(args.projects)]
    banks = {}
    rows = []
    for project, g in gold.groupby("project"):
        emails = load_emails(con, set(g.message_id))
        if len(emails) < 10:
            print(f"skip {project}: only {len(emails)} emails")
            continue
        dates = sorted(e["date"] for e in emails.values() if e["date"])
        mailbox = con.execute("SELECT mailbox FROM emails WHERE message_id=?",
                              (next(iter(emails)),)).fetchone()[0]
        pool = sorted({r[0] for r in con.execute(
            "SELECT message_id FROM emails WHERE mailbox=? AND date_utc BETWEEN ? AND ?",
            (mailbox, dates[0], dates[-1])) if r[0]} - set(emails))
        for level in args.levels:
            for run in range(args.runs):
                rng = random.Random(f"{args.seed}|degrade|{project}|{level}|{run}")
                if args.questions == "gold":
                    bank = get_bank(banks, llm, {project: emails}, project, run, args)
                    if not bank:
                        continue
                    own = bank["build_ids"]  # held-out threads never go into the wiki
                else:
                    own = sorted(emails)
                n_foreign = round(len(own) * level)
                keep = rng.sample(own, len(own) - n_foreign)
                mixed = {m: emails[m] for m in keep}
                mixed.update(load_emails(con, set(rng.sample(pool, min(n_foreign, len(pool))))))
                if args.questions == "gold":
                    res = score_with_bank(llm, list(mixed.values()), bank, rng, args)
                else:
                    res = score_set(llm, list(mixed.values()), rng, args)
                if res:
                    rows.append(dict(project=project, foreign_share=level, run=run,
                                     n_set=len(mixed), **res))
                    print(f"{project:20} foreign={level:.0%}  run {run}  HAR={res['har']:.3f}")
    if not rows:
        raise SystemExit("no results - check data/gold.csv and --projects")
    res = pd.DataFrame(rows)
    suffix = ("_goldq" if args.questions == "gold" else "") + ("_dryrun" if args.dry_run else "")
    out = Path(f"results/har_degrade{suffix}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False, float_format="%.3f")
    summary = res.groupby(["project", "foreign_share"]).har.agg(["mean", "std"]).reset_index()
    summary.to_csv(out.with_name(out.stem + "_summary.csv"), index=False, float_format="%.3f")
    print("\n" + summary.to_string(index=False, float_format="%.3f"))
    for project, g in summary.groupby("project"):
        m = g.sort_values("foreign_share")["mean"]
        ok = m.is_monotonic_decreasing and m.iloc[-1] < m.iloc[0]
        print(f"{project}: HAR {'drops' if ok else 'does NOT drop'} step by step with more foreign emails")
    print(f"\nLLM calls: {llm.calls} new, {llm.cached} from cache. "
          f"Tokens in/out: {llm.tokens_in}/{llm.tokens_out}")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="data/predictions.csv")
    ap.add_argument("--universe", default="data/universe.csv")
    ap.add_argument("--projects", nargs="*")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-heldout", type=int, default=10, help="held-out emails per set (x3 questions)")
    ap.add_argument("--max-wiki-emails", type=int, default=120)
    ap.add_argument("--max-body", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="fake LLM, no API calls, no cost")
    ap.add_argument("--out", default="results/har_v1.csv")
    ap.add_argument("--degrade", action="store_true", help="degradation test on data/gold.csv sets")
    ap.add_argument("--gold", default="data/gold.csv")
    ap.add_argument("--levels", type=float, nargs="*", default=[0.0, 0.1, 0.25, 0.5])
    ap.add_argument("--questions", choices=["set", "gold"], default="set",
                    help="set: questions from the scored set (old); gold: fixed bank from gold threads")
    args = ap.parse_args()

    con = sqlite3.connect(DB)
    if args.degrade:
        degrade(con, LLM(args.dry_run), args)
        con.close()
        return
    preds = pd.read_csv(args.predictions, dtype=str)
    if args.projects:
        preds = preds[preds.project.isin(args.projects)]
    if args.methods:
        preds = preds[preds.method.isin(args.methods)]
    mailbox_of = {}
    if Path(args.universe).exists():
        u = pd.read_csv(args.universe, dtype=str)
        for project, g in u.groupby("project"):
            mids = list(g.message_id[:50])
            r = con.execute(f"SELECT mailbox FROM emails WHERE message_id IN "
                            f"({','.join('?' * len(mids))}) LIMIT 1", mids).fetchone()
            mailbox_of[project] = r[0] if r else None

    llm = LLM(args.dry_run)
    gold = load_gold(con, args) if args.questions == "gold" else {}
    banks = {}
    rows = []
    for (method, project), g in preds.groupby(["method", "project"]):
        emails = load_emails(con, set(g.message_id))
        if len(emails) < 10:
            print(f"skip {method}/{project}: only {len(emails)} emails")
            continue
        dates = sorted(e["date"] for e in emails.values() if e["date"])
        mailbox = mailbox_of.get(project) or con.execute(
            "SELECT mailbox FROM emails WHERE message_id=?", (next(iter(emails)),)).fetchone()[0]
        for run in range(args.runs):
            rng = random.Random(f"{args.seed}|{method}|{project}|{run}")
            bank = get_bank(banks, llm, gold, project, run, args) if args.questions == "gold" else None
            if args.questions == "gold" and not bank:
                continue

            def score(es):
                return score_with_bank(llm, es, bank, rng, args) if bank else score_set(llm, es, rng, args)

            res = score(list(emails.values()))
            if res:
                rows.append(dict(method=method, project=project, run=run, n_set=len(emails), **res))
                print(f"{method:16} {project:20} run {run}  HAR={res['har']:.3f}")
            rand_ids = random_set(con, mailbox, len(emails), dates[0], dates[-1], rng)
            rand = load_emails(con, rand_ids)
            res = score(list(rand.values()))
            if res:
                rows.append(dict(method=f"random[{method}]", project=project, run=run,
                                 n_set=len(rand), **res))
                print(f"{'random':16} {project:20} run {run}  HAR={res['har']:.3f}")
    con.close()

    if not rows:
        raise SystemExit("no results - check data/predictions.csv and --projects")
    res = pd.DataFrame(rows)
    out = Path(args.out)
    if args.dry_run:
        out = out.with_name(out.stem + "_dryrun.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False, float_format="%.3f")

    mean = res.groupby(["method", "project"]).har.agg(["mean", "std"]).reset_index()
    real = mean[~mean.method.str.startswith("random[")].copy()
    base = mean[mean.method.str.startswith("random[")].copy()
    base["method"] = base.method.str[7:-1]
    summary = real.merge(base, on=["method", "project"], suffixes=("", "_random"))
    summary["delta"] = summary["mean"] - summary["mean_random"]
    summary.to_csv(out.with_name(out.stem + "_summary.csv"), index=False, float_format="%.3f")
    print("\n" + summary.to_string(index=False, float_format="%.3f"))
    print(f"\nLLM calls: {llm.calls} new, {llm.cached} from cache. "
          f"Tokens in/out: {llm.tokens_in}/{llm.tokens_out}")
    print("saved", out)


if __name__ == "__main__":
    main()
