import tarfile

PATH = "data/raw/enron_mail_20150507.tar.gz"

count = 0
people = set()
with tarfile.open(PATH, "r:gz") as tar:
    for member in tar:
        if not member.isfile():
            continue
        count += 1
        parts = member.name.split("/")
        if len(parts) > 1:
            people.add(parts[1])
        if count <= 3:
            print("=" * 60)
            print("FILE:", member.name)
            raw = tar.extractfile(member).read()
            print(raw[:800].decode("utf-8", errors="replace"))

print("=" * 60)
print("Total email files:", count)
print("Mailboxes (people):", len(people))
