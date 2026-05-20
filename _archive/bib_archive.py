
    # def main_parser(self, bibtex_string, as_latex=False):
    #     # https://github.com/sciunto-org/python-bibtexparser
    #     # https://bibtexparser.readthedocs.io/en/main/
    #     # https://stackoverflow.com/questions/491921/unicode-utf-8-reading-and-writing-to-files-in-python
    #     # https://bibtexparser.readthedocs.io/en/main/customize.html
    #     bibtex_string = bibtex_string.replace("\\" + "&", "&").replace("&", "\\" + "&")
    #     if as_latex:
    #         bib_database = bibtexparser.parse_string(
    #             bibtex_string,
    #             append_middleware=[
    #                 bm.LatexDecodingMiddleware(),
    #                 bm.SortBlocksByTypeAndKeyMiddleware(),
    #                 bm.LatexEncodingMiddleware(),
    #             ],
    #         )
    #     else:
    #         bib_database = bibtexparser.parse_string(
    #             bibtex_string,
    #             append_middleware=[
    #                 bm.LatexDecodingMiddleware(),
    #                 bm.SortBlocksByTypeAndKeyMiddleware(),
    #             ],
    #         )

    #     return bibtexparser.write_string(bib_database).replace("https://doi.org/", "")
