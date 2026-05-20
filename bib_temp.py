import codecs
from pathlib import Path

root = Path(".")
bib_files = list(root.rglob("*.bib"))

    
if __name__ == "__main__":
    for filename in bib_files:
        # filename = "yefan.bib"
        print(f"Checking {filename}")
        target = "\u2705"  # U+202F NARROW NO-BREAK SPACE

        with codecs.open(filename, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                if target in line:
                    # find all positions of U+202F in this line
                    positions = [i for i, ch in enumerate(line) if ch == target]
                    print(f"Line {lineno}: positions {positions}")
                    # optional: show the line with repr so invisible chars are obvious
                    print("  ", repr(line))
