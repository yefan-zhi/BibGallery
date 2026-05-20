from bib import *

if __name__ == "__main__":
    # BibUtils.utf8_to_latex_file("yefan.bib", "yefan_latex.bib")
    keys = BibUtils.keys_from_typ_file("temp.typ")
    print(keys)
    
    # BibUtils.keys_to_bib_file(keys, "yefan.bib", "yefan_selected.bib")