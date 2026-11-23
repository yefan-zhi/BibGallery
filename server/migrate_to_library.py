"""One-time: move every category folder (a folder holding a .bib) from the root into Library/.

Close JabRef and stop the BibGallery service first. Box syncs the move as a rename.
The bib `file` fields are relative, so nothing inside the bibs changes.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"server", "extension", "CLAUDE", "Library", "_archive"}


def main():
    lib = ROOT / "Library"
    lib.mkdir(exist_ok=True)
    moved = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d.name in SKIP or d.name[0] in "._":
            continue
        if not any(p.suffix == ".bib" for p in d.iterdir()):
            continue
        target = lib / d.name
        if target.exists():
            sys.exit(f"! {target} already exists; resolve manually")
        os.rename(d, target)
        moved.append(d.name)
        print(f"moved {d.name} -> Library/{d.name}")
    for old in ("_mac_html", "_win_html"):  # replaced by _html/ (relative links, both platforms)
        if (ROOT / old).is_dir():
            shutil.rmtree(ROOT / old)
            print(f"removed {old}/ (replaced by _html/)")
    print(f"done: {len(moved)} categories")


if __name__ == "__main__":
    main()
