# master-thesis-enron

Code for my master thesis at SRH Hamburg, together with AIcoo.

Idea: find the emails that belong to one project in the Enron data, then check how good an LLM-generated wiki about that project is. First test project is Sun Devil (Transwestern pipeline, 2001-2002).

## Data

- CMU Enron dataset (enron_mail_20150507.tar.gz). No attachments. I load it into SQLite (data/processed/enron.db).
- EDRM v2 PST files from Hugging Face (intellekthq/enron-ferc-pst) for the attachments. I only download the mailboxes I need. License CC BY 3.0 US, source ZL Technologies.

Data is not in the repo because it is too big.

## Scripts

- load_enron.py - loads the CMU archive into SQLite
- keyword_search.py - keyword search, output in results/keyword_*.csv
- find_attachments.py - finds attachment names in the email text
- gantt_sun_devil.py - gantt chart of the Sun Devil plan
- plan_vs_actual.py - plan vs. email activity per month
- eval_folders.py - checks keyword search against the project folders the Enron people made
- show_email.py - shows one email by id
- predict_graph.py - Method B, Louvain graph clustering over people and time
- predict_llm.py - Method C, LLM decides borderline emails from A and B (--dry-run to test)
- bootstrap_eval.py - 95% bootstrap intervals and significance vs. keyword search
- sensitivity.py - how A and B change with seed share, k and Louvain resolution
- plots.py - figures for the Results chapter (thesis/figures)
- har.py - held-out answer rate vs. random baseline (--dry-run tests it without API calls)

Run from the repo root:

    .\.venv\Scripts\python.exe scripts\<script>.py

For the attachments I use readpst in WSL:

    readpst -S -q -o data/attachments/<mailbox> data/raw/zl_<mailbox>_000.pst

## Notes so far

- Only 11 MS Project files in the whole dataset, so most project work was done over email.
- Keyword search only finds 22-72% of the emails in the project folders. It misses emails from before the project had a name, other project names, and emails about partners.

Thesis (LaTeX) is in the thesis folder.
