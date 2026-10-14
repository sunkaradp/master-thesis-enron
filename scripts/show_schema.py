import sqlite3
c = sqlite3.connect("data/processed/enron.db")
for name, sql in c.execute("select name, sql from sqlite_master where type in ('table','view')"):
    n = c.execute(f'select count(*) from "{name}"').fetchone()[0]
    print(f"\n-- {name}: {n} rows\n{sql}")
