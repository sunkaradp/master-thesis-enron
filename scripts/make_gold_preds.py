import pandas as pd
g = pd.read_csv("data/gold.csv", dtype=str)
print(g.project.value_counts())
out = g[["project", "message_id"]].copy()
out.insert(0, "method", "gold")
out.to_csv("data/predictions_gold.csv", index=False)
names = [p for p in g.project.unique() if "sun" in p.lower()]
print()
for n in names:
    print("python scripts\\har.py --predictions data\\predictions_gold.csv --projects", n, "--methods gold --runs 3 --max-heldout 30 --out results\\har_gold_sun.csv")
