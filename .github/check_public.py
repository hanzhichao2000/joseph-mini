"""Check the Git index before publication. Requires Python 3 and Git only."""

import subprocess

TERMS = "keywords/public-boundary.txt"
ALLOW = ".github/public-files.allow"
CAP = 3000
BINARY = {
    "tests/fixtures/experimental/research_governance/series.npz": (
        "1a05ae31a0f7225099bde250f342cf687a406626"
    )
}


def entries(text):
    return [s.strip() for s in text.splitlines() if s.strip() and not s.lstrip().startswith("#")]


def check():
    files = {}
    for row in subprocess.check_output(["git", "ls-files", "--stage", "-z"]).split(b"\0"):
        if not row:
            continue
        header, path = row.split(b"\t", 1)
        mode, oid, stage = header.split()
        if mode not in (b"100644", b"100755") or stage != b"0":
            raise ValueError("Only regular, merged files are allowed")
        files[path.decode()] = oid.decode()

    def read(name):
        return subprocess.check_output(["git", "cat-file", "blob", files[name]])

    if ALLOW not in files or TERMS not in files:
        raise ValueError("Missing public policy input")
    allowed = set(entries(read(ALLOW).decode()))
    if allowed != set(files):
        raise ValueError("File list differs from the publication allowlist")
    terms = [term.casefold() for term in entries(read(TERMS).decode())]
    if not terms:
        raise ValueError("Empty keyword list")
    for name, oid in files.items():
        if BINARY.get(name) == oid:
            continue
        text = read(name).decode()
        if "\0" in text or len(text.splitlines()) > CAP:
            raise ValueError("Binary content or line limit exceeded")
        if name == TERMS:
            text = "\n".join(s for s in text.splitlines() if s.lstrip().startswith("#"))
        content = ("/" + name + "\n" + text).casefold()
        if any(t in content for t in terms):
            raise ValueError("Public keyword match")


if __name__ == "__main__":
    try:
        check()
    except UnicodeError:
        raise SystemExit("Expected UTF-8 text") from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
