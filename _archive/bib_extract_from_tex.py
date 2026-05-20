import re
import bibtexparser



def extract_bib(file_in, file_out, keys):

    with open(file_in, "r", encoding="utf-8") as f:
        library = bibtexparser.parse_string(f.read())
    
    filtered = bibtexparser.Library()

    for block in library.blocks:
        if isinstance(block, bibtexparser.model.Entry) and block.key in keys:
            filtered.add(block)
            
    # Write output
    with open(file_out, "w", encoding="utf-8") as f:
        f.write(bibtexparser.write_string(filtered))


if __name__ == "__main__":
    keys = extract_cite_keys_from_tex("temp.tex")
    extract_bib("yefan_latex.bib", "yefan_latex_selected.bib", keys)
