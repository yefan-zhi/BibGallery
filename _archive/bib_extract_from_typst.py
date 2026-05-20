import re
import bibtexparser
import os
import re



from pathlib import Path


def get_all_typ_files(root="."):
    return [
        p
        for p in Path(root).rglob("*")
        if p.is_file() and p.suffix == ".typ" and p.name != "unused_citations.typ"
    ]


def is_this_key_shadowed(key: str, keys: set) -> bool:
    """check if a key is a substring of any other key in the set"""
    for other_key in keys:
        if other_key != key and key in other_key:
            return True
    return False


def is_this_key_used(key: str, files) -> bool:
    """check if a key is used in the given text"""
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            text = f.read()
        if key in text:
            return True
    return False


def extract_bib(all_keys: set, files, used, output_file="unused_citations.typ"):
    keys = []
    for key in all_keys:
        if used ^ is_this_key_used(key, files):
            keys.append(key)

    print(f"- Total selected citation keys: {len(keys)}")


    with open(output_file, "w", encoding="utf-8") as f:
        for key in sorted(keys):
            f.write(f"\@{key}\n\n")
            f.write(f"#cite(<{key}>, form: \"full\")\n\n")

    print(f"- Unused citation keys written to {output_file}")


if __name__ == "__main__":
    # all_files = get_all_typ_files(".")
    all_files = ["temp.typ"]

    shadowed_keys = []
    for key in sorted(all_keys):
        if is_this_key_shadowed(key, all_keys):
            shadowed_keys.append(key)
    if shadowed_keys:
        print(f"! Total shadowed citation keys: {len(shadowed_keys)}")
        for key in shadowed_keys:
            print(f"  Shadowed key: {key}")
    else:
        print("- No shadowed citation keys found")

    extract_bib(all_keys, all_files, used=True, output_file="unused_citations.typ")