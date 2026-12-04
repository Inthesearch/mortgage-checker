"""Re-hash docs/*.txt and compare with the sha256 recorded in sources.yaml.

Run:  python -m scripts.check_docs_hash
No network: checks only the files on disk against what was last recorded.
"""
import hashlib
from pathlib import Path

import yaml

SOURCES = Path("sources.yaml")
DOCS = Path("docs")


def file_hash(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    config = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))
    problems = []
    for src in config["sources"]:
        path = DOCS / f"{src['id']}.txt"
        if not path.exists():
            problems.append(f"{src['id']}: MISSING ({path})")
            continue
        recorded = src.get("sha256")
        actual = file_hash(path)
        if not recorded:
            problems.append(f"{src['id']}: no sha256 recorded")
        elif recorded != actual:
            problems.append(f"{src['id']}: CHANGED (recorded {recorded[:12]}…, file {actual[:12]}…)")
    for line in problems:
        print(line)
    if not problems:
        print("unchanged")


if __name__ == "__main__":
    main()