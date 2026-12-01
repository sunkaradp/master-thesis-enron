"""Method C: LLM-assisted assignment of borderline emails.

Per project:
  1. keyword hits are accepted as they are
  2. candidates = emails found by Method A or B but not by keyword search
  3. a model writes a short project description from a sample of keyword hits
     (name, goal, people, time span, other names) - no labels are used
  4. the model reads the description and each candidate email and answers YES or NO
Method "llm" = keyword hits + candidates with YES.

The model is set in har.py (MODEL). Every LLM call is cached in data/cache/har/
(same cache as har.py). Results in the thesis: Claude Sonnet, all seven projects,
01.12.2026; an earlier deepseek-chat run for sun_devil_hyatt is kept in
data/predictions_deepseek_backup.csv.

Run from the repo root (after predict.py and predict_graph.py):
  python scripts/predict_llm.py --dry-run                    # test, no API calls
  python scripts/predict_llm.py sun_devil_hyatt              # one project, needs ANTHROPIC_API_KEY
  python scripts/predict_llm.py                              # all projects
"""
import argparse
import random
import sqlite3
from pathlib import Path

import pandas as pd

from har import LLM
from predict import PROJECTS, embed, keyword_hits, load_mailbox, seeded_clusters
from predict_graph import graph_select, load as load_graph

DB = Path("data/processed/enron.db")
OUT = Path("data/predictions.csv")

DESCRIBE = (
    "Below are emails from the mailbox of an Enron employee that mention the project "
    "\"{name}\". Write a short project description (max 200 words) for someone who has to "
    "decide if other emails belong to this project: the goal of the project, the main "
    "people and companies, the time span, places and equipment, and other names or "
    "working titles used for it. Facts only.\n\nEMAILS:\n\n{emails}"
)
ASSIGN = (
    "PROJECT DESCRIPTION:\n{description}\n\n"
    "Does the following email belong to this project? It belongs if it discusses the "
    "project's business (status, costs, decisions, meetings, partners, permits), even "
    "without naming it. It does not belong if it is about another project, a newsletter, "
    "or only mentions the project in passing.\n\nEMAIL:\n{email}\n\n"
    "Answer with one word: YES or NO."
)


def load_details(con, mailbox):
    out = {}
    for h, date, sender, subject, body in con.execute(
            "SELECT body_hash, date_utc, sender, subject, body FROM emails WHERE mailbox=? ORDER BY id",
            (mailbox,)):
        out.setdefault(h, f"Date: {(date or '')[:10]}\nFrom: {sender or ''}\n"
                          f"Subject: {subject or ''}\n\n{(body or '')[:1500]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="*")
    ap.add_argument("--dry-run", action="store_true", help="fake LLM, no API calls, no cost")
    ap.add_argument("--sample", type=int, default=30, help="keyword hits used for the description")
    ap.add_argument("--max-candidates", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    names = args.projects or list(PROJECTS)
    con = sqlite3.connect(DB)
    llm = LLM(args.dry_run)
    rows = []
    for project in names:
        mailbox, query = PROJECTS[project]
        emails, mids = load_mailbox(con, mailbox)
        kw = keyword_hits(con, mailbox, query) & set(emails)
        hashes, X = embed(mailbox, emails)
        a, _ = seeded_clusters(hashes, X, kw)
        g_emails, _ = load_graph(con, mailbox)
        b, _, _ = graph_select(g_emails, kw & set(g_emails))
        details = load_details(con, mailbox)
        candidates = sorted((a | b) - kw)
        rng = random.Random(f"{args.seed}|{project}")
        if len(candidates) > args.max_candidates:
            print(f"  {len(candidates)} candidates, checking a random {args.max_candidates}")
            candidates = sorted(rng.sample(candidates, args.max_candidates))
        if not kw:
            print(f"{project}: no keyword hits, skipped")
            continue

        sample = rng.sample(sorted(kw), min(args.sample, len(kw)))
        description = llm("describe", DESCRIBE.format(
            name=project.replace("_", " "),
            emails="\n\n---\n\n".join(details[h][:800] for h in sample)), max_tokens=600)
        accepted = {h for h in candidates
                    if llm("assign", ASSIGN.format(description=description, email=details[h]),
                           max_tokens=5).strip().upper().startswith("YES")}
        print(f"{project} ({mailbox}): keyword={len(kw)}  candidates={len(candidates)}  "
              f"accepted={len(accepted)}  llm={len(kw | accepted)}")
        rows += [("llm", project, m) for h in kw | accepted for m in mids[h]]
    con.close()

    if args.dry_run:
        print(f"\nDry run: predictions not saved. LLM calls: {llm.calls} new, {llm.cached} cached")
        return
    new = pd.DataFrame(rows, columns=["method", "project", "message_id"])
    if OUT.exists():
        old = pd.read_csv(OUT, dtype=str)
        new = pd.concat([old[~(old.project.isin(names) & (old.method == "llm"))], new])
    new.to_csv(OUT, index=False)
    print(f"\nLLM calls: {llm.calls} new, {llm.cached} from cache. "
          f"Tokens in/out: {llm.tokens_in}/{llm.tokens_out}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
