# AI usage

I use Claude (Anthropic) for code and for first drafts of thesis text. All analysis decisions and manual labeling are my own work. I rewrite every drafted paragraph in my own words, and I check every cited paper myself before submission.

| Date | Tool | Used for |
|---|---|---|
| 2026-10-12 | Claude (Anthropic) | Code help for find_attachments, gantt_sun_devil, plan_vs_actual, eval_folders, build_reference, precision, label_sample, cluster_eval, hybrid_eval, CI workflow, README draft |
| 2026-10-12 | Claude (Anthropic) | First drafts of Introduction, Data, Method and preliminary Results; outlines for Related Work, Discussion, Conclusion (to be written by me); main.tex with biblatex; references.bib |
| 2026-10-15 | Claude (Anthropic) | har.py (held-out answer rate), thesis layout fixes |
| 2026-10-16 | Claude (Anthropic) | Code: predict_graph.py (Method B), predict_llm.py (Method C), bootstrap_eval.py, sensitivity.py, degradation test in har.py |
| 2026-10-16 | Claude (Anthropic) | First drafts of Related Work (with 25 new references, checked against the publisher pages), Results section 5.2 from benchmark_v1.csv, Discussion sections Failure Cases and Limitations |
| 2026-12-01 | Claude (Anthropic) | Review of the HAR results and the degradation test; har.py: fixed gold question bank (--questions gold), atomic cache writes, model setting; keyword_miss.py; docstring of predict_llm.py; first drafts of Sections 2.7 (baselines table) and figure 2.1, 4.2, 4.7, 5.4-5.7 (incl. keyword-miss and Method C tables), updates in Chapters 1, 3 and 6.4 |

Enron email text (public data) was shared with Claude while debugging and reviewing results. Model calls for the experiments themselves (held-out answer rate, Method C) went to the API of DeepSeek (from 16.10.2026) and Anthropic (from 17.11.2026).
