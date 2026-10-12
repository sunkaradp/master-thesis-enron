import sqlite3, sys
con = sqlite3.connect("data/processed/enron.db")
d, s, subj, body = con.execute("SELECT date_utc, sender, subject, body FROM emails WHERE id = ?", (int(sys.argv[1]),)).fetchone()
print(d, "|", s, "|", subj, "\n\n", body)
