"""
TM implementation audit, revision 2 (Task 11): check that every file or
directory a document refers to is actually in the repository (tracked by
git, not merely present on this machine).

Scans the given Markdown files for path-like tokens in backticks or Markdown
links (anything with a "/" or a known file extension), resolves them
against the repository root (paper 3/), and reports each as

  tracked    in the repository (git ls-files), or a directory containing
             tracked files
  missing    referred to, but not in the repository (a bare file name
             counts as present when a tracked file has that name)
  external   a location outside the repository (~/..., /Users/...), which
             a document should not cite as available material

Exit status 1 if anything is missing. Usage:
  83_check_references.py TM_IMPLEMENTATION_AUDIT.md AUDIT_TABLES.md REPRODUCE_AUDIT.md
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = (".py", ".json", ".npy", ".md", ".log", ".txt", ".sh", ".xml", ".png", ".csv")
TOKEN = re.compile(r"`([^`\s]+)`|\]\(([^)\s]+)\)")


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    files = set(out.split("\n")) - {""}
    dirs = {str(Path(f).parent) for f in files}
    for f in list(dirs):
        p = Path(f)
        while str(p) not in (".", ""):
            dirs.add(str(p))
            p = p.parent
    return files, dirs


def candidates(text):
    for m in TOKEN.finditer(text):
        tok = (m.group(1) or m.group(2)).strip().rstrip(".,;:")
        if tok.startswith(("http", "#")) or "*" in tok or "{" in tok or "<" in tok:
            continue
        if "/" in tok or tok.endswith(EXT):
            yield tok.split("#")[0]


def main():
    files, dirs = tracked()
    basenames = {Path(f).name for f in files}
    bad = 0
    for doc in sys.argv[1:]:
        text = (ROOT / doc).read_text()
        seen = set()
        for tok in candidates(text):
            if tok in seen:
                continue
            seen.add(tok)
            if tok.startswith(("~", "/")):
                print(f"{doc}: external  {tok}")
                continue
            p = tok.rstrip("/")
            # a bare script name refers to scripts/<name>
            options = [p, f"scripts/{p}", f"tests/{p}"]
            if any(o in files or o in dirs for o in options):
                continue
            if "/" not in p and not p.endswith(EXT):
                continue
            # a bare file name (e.g. cap_idx.npy, written once per pair) refers
            # to files of that name anywhere in the repository
            if "/" not in p and p in basenames:
                continue
            # function references such as scripts/18_openset_eval.py:Calibrated
            if ":" in p and p.split(":")[0] in files:
                continue
            print(f"{doc}: MISSING   {tok}")
            bad += 1
    print(f"{bad} missing reference(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
