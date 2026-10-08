"""Load the Enron maildir archive into a SQLite database with full-text search."""
import email
import hashlib
import sqlite3
import tarfile
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ARCHIVE = Path("data/raw/enron_mail_20150507.tar.gz")
DB = Path("data/processed/enron.db")
BATCH = 1000


def clean(value):
    """Collapse folded header lines into one line."""
    return " ".join(str(value).split()) if value else ""


def get_body(msg):
    if msg.is_multipart():
        parts = [p for p in msg.walk() if p.get_content_type() == "text/plain"]
    else:
        parts = [msg]
    texts = []
    for part in parts:
        payload = part.get_payload(decode=True) or b""
        charset = part.get_content_charset() or "latin-1"
        texts.append(payload.decode(charset, errors="replace"))
    return "\n".join(texts)


def get_date(msg):
    try:
        return parsedate_to_datetime(msg["Date"]).astimezone(timezone.utc).isoformat()
    except Exception:
        return None


def main():
    DB.parent.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.execute("""
        CREATE TABLE emails (
            id INTEGER PRIMARY KEY,
            path TEXT UNIQUE,
            mailbox TEXT,
            folder TEXT,
            message_id TEXT,
            date_utc TEXT,
            sender TEXT,
            recipients_to TEXT,
            recipients_cc TEXT,
            recipients_bcc TEXT,
            subject TEXT,
            body TEXT,
            body_hash TEXT
        )""")

    rows, total, failed = [], 0, 0
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = member.name.split("/")  # maildir/<mailbox>/<folder...>/<n>.
            try:
                msg = email.message_from_bytes(tar.extractfile(member).read())
                body = get_body(msg)
                rows.append((
                    member.name,
                    parts[1],
                    "/".join(parts[2:-1]),
                    clean(msg["Message-ID"]),
                    get_date(msg),
                    clean(msg["From"]),
                    clean(msg["To"]),
                    clean(msg["Cc"]),
                    clean(msg["Bcc"]),
                    clean(msg["Subject"]),
                    body,
                    hashlib.sha1((clean(msg["Subject"]) + body).encode("utf-8", "replace")).hexdigest(),
                ))
            except Exception as exc:
                failed += 1
                print("FAILED:", member.name, exc)
            if len(rows) >= BATCH:
                con.executemany("INSERT INTO emails (path, mailbox, folder, message_id, date_utc, sender, "
                                "recipients_to, recipients_cc, recipients_bcc, subject, body, body_hash) "
                                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
                con.commit()
                total += len(rows)
                rows = []
                if total % 50000 == 0:
                    print(f"{total:,} emails loaded")
    if rows:
        con.executemany("INSERT INTO emails (path, mailbox, folder, message_id, date_utc, sender, "
                        "recipients_to, recipients_cc, recipients_bcc, subject, body, body_hash) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        total += len(rows)
    con.commit()

    print("Building indexes and full-text search ...")
    con.execute("CREATE INDEX idx_mailbox ON emails(mailbox)")
    con.execute("CREATE INDEX idx_sender ON emails(sender)")
    con.execute("CREATE INDEX idx_date ON emails(date_utc)")
    con.execute("CREATE INDEX idx_hash ON emails(body_hash)")
    con.execute("CREATE VIRTUAL TABLE emails_fts USING fts5(subject, body, content='emails', content_rowid='id')")
    con.execute("INSERT INTO emails_fts(emails_fts) VALUES('rebuild')")
    con.commit()

    unique = con.execute("SELECT COUNT(DISTINCT body_hash) FROM emails").fetchone()[0]
    print(f"Done. Loaded: {total:,} | Failed: {failed} | Unique (by subject+body): {unique:,}")
    con.close()


if __name__ == "__main__":
    main()
