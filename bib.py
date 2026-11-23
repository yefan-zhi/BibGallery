__author__ = "Yefan Zhi"

import os
import pathlib
import re
from datetime import datetime

import bibtexparser
import bibtexparser.middlewares as bm


class QuickUtils:
    def compress_string(string: str, max_length: int = 128) -> str:
        if len(string) <= max_length:
            return string
        else:
            return string[: max_length - 18] + " ... " + string[-13:]

    def convert_utf8_file_to_latex_file(file_in: str, file_out: str):
        with open(file_out, "w", encoding="utf-8") as out:
            with open(file_in, "r", encoding="utf-8") as bibtex_file:
                bibtex_string = bibtex_file.read()
                bibtex_string = BibUtils.utf8_to_latex_string(bibtex_string)
                out.write(bibtex_string)

class BibUtils:
    @staticmethod
    def analyse_citation_key(string):
        string = string.split("::")[-1]
        pattern = r"-(\d{4})-"  # regex pattern to match four-digit numbers
        match = re.search(pattern, string)
        if match:
            year = match.group()[1:-1]
            index = match.start()  # position where the year starts
            author = string[:index]
            theme = string[index + len(year) + 2 :]
            if theme.rsplit("-", 1)[-1].isdecimal():
                theme, suffix = theme.rsplit("-", 1)
                suffix = "-" + suffix
            else:
                suffix = ""
            return author, year, theme, suffix
        else:
            return None, None, None, None

    @staticmethod
    def utf8_to_latex_string(bibtex_string: str) -> str:
        bib_database = bibtexparser.parse_string(
            bibtex_string, append_middleware=[bm.LatexEncodingMiddleware()]
        )

        # Loop through each entry and clean url/eprint fields
        for entry in bib_database.entries:
            for field in ["url", "eprint", "URL", "EPRINT", "doi", "DOI"]:
                if field in entry:
                    # Remove \url{...} using regex
                    match = re.match(r"\\url\{(.+)\}", entry[field])
                    if match:
                        entry[field] = match.group(1)

            # Fix LaTeX special characters like Jo\~ao → Jo{\~a}o
            for key, value in entry.items():
                # This fixes all \~x patterns by wrapping them: \~a -> {\~a}
                entry[key] = re.sub(r"\\~([a-zA-Z])", r"{\\~\1}", value)

        return (
            bibtexparser.write_string(bib_database)
            .replace(r"\&amp;", r"\&")
            .replace("https://doi.org/", "").replace("\{", "{").replace("\}", "}")
        )

    @staticmethod
    def utf8_to_latex_file(file_in: str, file_out: str):
        with open(file_out, "w", encoding="utf-8") as out:
            with open(file_in, "r", encoding="utf-8") as bibtex_file:
                bibtex_string = bibtex_file.read()
                out.write(BibUtils.utf8_to_latex_string(bibtex_string))

    @staticmethod
    def keys_from_bib_file(file_in: str) -> list:
        with open(file_in, "r", encoding="utf-8") as f:
            library = bibtexparser.parse_string(f.read())

        citation_keys = []

        for block in library.blocks:
            if isinstance(block, bibtexparser.model.Entry):
                citation_keys.append(block.key)

        citation_keys = sorted(set(citation_keys))
        return citation_keys

    @staticmethod
    def keys_from_tex_file(file_in: str) -> list:

        def strip_comments_from_tex(text: str) -> str:
            """Remove LaTeX comments (everything after an unescaped % on a line)."""
            lines = []
            for line in text.splitlines():
                # split on % that is NOT escaped with a backslash
                parts = re.split(r"(?<!\\)%", line, maxsplit=1)
                lines.append(parts[0])
            return "\n".join(lines)

        # Extract citation keys from LaTeX text.

        # Matches commands like:
        # \cite{key}
        # \citet{key1,key2}
        # \citep[see][p. 3]{key}
        # \autocite{key}
        # etc.

        # Regex for cite-like commands:
        #   \somethingcite or \cite, \citet, \citep, etc. (optionally with *)
        #   optional [..] arguments
        #   then {keys}
        cite_pattern = re.compile(
            r"""
            \\             # backslash
            (?:            # command names:
                [A-Za-z@]*cite\*?   # \cite, \citet, \citep, \autocite, \parencite, etc.
            )
            \s*
            (?:\[[^\]]*\]\s*)*      # optional [..] arguments (one or more)
            \{([^}]*)\}             # {key1,key2,...}
            """,
            re.VERBOSE,
        )

        keys = []
        with open(file_in, "r", encoding="utf-8") as tex_in:
            tex = strip_comments_from_tex(tex_in.read())
            for match in cite_pattern.finditer(tex):
                key_block = match.group(1)
                # split by comma and strip spaces/newlines
                for k in key_block.split(","):
                    k = k.strip()
                    if k and not ":" in k:
                        keys.append(k)

        # unique, sorted
        unique_keys = sorted(set(keys))
        return unique_keys

    @staticmethod
    def keys_from_typ_file(file_in: str) -> list:

        def strip_comments_from_typst(text: str) -> str:
            """
            Remove Typst comments:
            - line comments starting with //
            - block comments /* ... */
            """
            # 1. Remove block comments (including multiline)
            text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)

            # 2. Remove line comments
            lines = []
            for line in text.splitlines():
                parts = re.split(r"//", line, maxsplit=1)
                lines.append(parts[0])

            return "\n".join(lines)

        cite_pattern = re.compile(
            r"""
            (?:                             # either form:
                @(?P<at>[A-Za-z0-9-]+)      #   @key
                (?=$|[\s.,;:!?()\[\]{}"'])  #   followed by space/punct/end
            |
                <(?P<angle>[A-Za-z0-9-]+)>  #   <key>
            )
            """,
            re.VERBOSE,
        )

        keys = []
        with open(file_in, "r", encoding="utf-8") as typst_in:
            typst = strip_comments_from_typst(typst_in.read())
            for match in cite_pattern.finditer(typst):
                key_block = match.group(1) or match.group(2)
                # split by comma and strip spaces/newlines
                for k in key_block.split(","):
                    k = k.strip()
                    if k and not ":" in k:
                        keys.append(k)

        # unique, sorted
        unique_keys = sorted(set(keys))
        return unique_keys

    @staticmethod
    def keys_to_bib_file(keys: list, file_in: str, file_out: str):
        with open(file_in, "r", encoding="utf-8") as f:
            library = bibtexparser.parse_string(f.read())

        filtered = bibtexparser.Library()

        for block in library.blocks:
            if isinstance(block, bibtexparser.model.Entry) and block.key in keys:
                filtered.add(block)

        # Write output
        with open(file_out, "w", encoding="utf-8") as f:
            f.write(bibtexparser.write_string(filtered))


class BibUpdater:
    def __init__(self, platforms, current_platform, selected_categories=[]):
        self.platforms = platforms
        self.current_platform = current_platform
        self.selected_categories = selected_categories
        self.box_root_path = {
            "mac": "/Users/yefanzhi/Library/CloudStorage/Box-Box",
            "win": "C:/Users/28766/Box",
        }

    def generate_html_files_and_collect_bibs(self, bib_joined_file):

        # print("[GENERATE HTML FILES]")
        with open(bib_joined_file, "w", encoding="utf-8") as out:
            now = datetime.now()
            out.write("% Generated on " + now.strftime("%Y-%m-%d %H:%M:%S") + "\n\n")

        for category in sorted(os.listdir()):
            if (
                not os.path.isfile(category)
                and category[0] != "."
                and category[0] != "_"
                and (
                    not self.selected_categories or category in self.selected_categories
                )
            ):
                self.generate_html_for_category(category, bib_joined_file)
        print()

    def generate_html_for_category(self, category, bib_joined_file):
        # for simplicity, only generate those with bibtex

        # current_path_this_platform = pathlib.Path.cwd()  # Get the current working directory
        current_path = {
            platform: self.box_root_path[platform] + "/YefanBox/YefanBibliographies2"
            for platform in self.platforms
        }
        # current_path = {
        #     "mac": "/Users/yefanzhi/Library/CloudStorage/Box-Box/YefanBox/YefanBibliographies2",
        #     "win": "C:/Users/28766/Box/YefanBox/YefanBibliographies2",
        # }
        category_path = {
            platform: current_path[platform] + "/" + category
            for platform in self.platforms
        }
        # print(f"[{category_path}]")

        # find the bib file
        bib_file = None
        for file in sorted(os.listdir(category)):
            if file.endswith(".bib"):
                bib_file = os.path.join(category, file)
                break

        if bib_file is None:
            print(f"! No .bib file found in category: {category}")
            return

        # load the bib file
        with open(bib_file, "r", encoding="utf-8") as bibtex_file:
            bibtex_string = bibtex_file.read().replace("&amp;", "&")

        bib_database = bibtexparser.parse_string(bibtex_string)
        category_dict = {}
        n_entry = len(bib_database.entries)
        n_pdf = 0
        n_img = 0
        for entry in bib_database.entries:
            citation_key = entry.key
            author, _, theme, suffix = BibUtils.analyse_citation_key(citation_key)

            if theme is None:
                theme = "Temp"
            if author is None:
                author = "N/A"
            entry["theme"] = theme # + suffix if suffix else theme
            entry["zuozhe"] = author
            # print(f"  - Processing {citation_key} in {theme} ...")
            files_string = entry.get("file")
            title = entry.get("title")
            title = title.value.replace("{", "").replace("}", "") if title is not None else "No Title"
            title = QuickUtils.compress_string(title)

            figure_string = {platform: "" for platform in self.platforms}

            pdf_string = {platform: None for platform in self.platforms}

            files = []

            if files_string is not None:
                files_string_list = files_string.value.split(";")

                # files = [x.split(":")[1] for x in files_string.value.split(";")]
                # 1. convert absolute path to relative path
                for i, file_string in enumerate(files_string_list):
                    # print(f"    - Processing file string: {file_string} ...")
                    # jabref on windows file problem
                    # file_string = file_string.replace("C\:/", "C:/")
                    try:
                        parts = re.split(r"(?<!\\):", file_string, maxsplit=2)
                        a, b, c = parts
                    except ValueError:
                        raise NameError(
                            f'! Problem with file string "{file_string}" of "{citation_key}"'
                        )

                    # absolute path starts with / (mac) or drive letter (win)
                    if b[0] == "/":
                        # verify that this is under the category path
                        path_obj = pathlib.Path(b)

                        try:
                            relative_path = path_obj.relative_to(category_path["mac"])
                            b = str(relative_path)
                            files_string_list[i] = f"{a}:{b}:{c}"
                        except ValueError:
                            raise NameError(
                                f'! Problem with absolute file location "{file_string}" of "{citation_key}"'
                            )
                    else:
                        b = b.replace("\\:", ":")
                        if b[1] == ":":
                            # verify that this is under the category path
                            path_obj = pathlib.Path(b)

                            try:
                                relative_path = path_obj.relative_to(
                                    category_path["win"]
                                )
                                b = str(relative_path)
                                files_string_list[i] = f"{a}:{b}:{c}"
                            except ValueError:
                                raise NameError(
                                    f'! Problem with absolute file location "{b}" of "{citation_key}"'
                                )
                    files.append(b)

                files_string = ";".join(files_string_list)
                entry["file"] = files_string
                # print(files)

                # 2. find pdf
                for file_entry in files:
                    if file_entry.lower().endswith((".pdf")):
                        n_pdf += 1
                        for platform in self.platforms:
                            pdf_string[platform] = (
                                f"file:///{category_path[platform]}/{file_entry}"
                            )
                        break

                # 3. find images
                for file_entry in files:
                    if file_entry.lower().endswith(
                        (".png", ".jpg", ".jpeg", ".bmp", ".gif")
                    ):
                        n_img += 1
                        for platform in self.platforms:
                            figure_string[
                                platform
                            ] += f'<a href="{pdf_string[platform]}"><div class="image"><img src="file:///{category_path[platform]}/{file_entry}"></div></a>\n'

            html_string = {
                platform: (
                    f'<div class="title-box"><h4><div class="s">{citation_key}</div><div class="divider"></div><a href="{pdf_string[platform]}">{title}</a></h4></div>\n'
                    if pdf_string[platform] is not None
                    else f'<div class="title-box"><h4><div class="s">{citation_key}</div><div class="divider"></div>{title}</h4></div>\n'
                )
                for platform in self.platforms
            }
            if theme not in category_dict:
                category_dict[theme] = {platform: [] for platform in self.platforms}
            for platform in self.platforms:
                category_dict[theme][platform].append(
                    html_string[platform] + figure_string[platform]
                )

        # save updated bib file
        bibtex_string = bibtexparser.write_string(bib_database)

        with open(bib_joined_file, "a", encoding="utf-8") as out:
            out.write(bibtex_string)

        with open(bib_file, "w", encoding="utf-8") as out:
            out.write(bibtex_string)

        # load head file
        head_file_path = "head.html"
        head_string = ""
        if os.path.isfile(head_file_path):
            with open(head_file_path, "r", encoding="utf-8") as head_file:
                head_string = head_file.read()

        # load style file
        style_file_path = "style.css"
        style_string = ""
        if os.path.isfile(style_file_path):
            with open(style_file_path, "r", encoding="utf-8") as style_file:
                style_string = style_file.read()

        # get body string
        output_html = {platform: "" for platform in self.platforms}
        sidebar_html = ""
        for theme in sorted(category_dict.keys()):
            for platform in self.platforms:
                output_html[
                    platform
                ] += f'<span  id="{theme}"></span><div class="theme-box"><h2>{theme}</h2>\n'
            for platform in self.platforms:
                for entry_html in category_dict[theme][platform]:
                    output_html[platform] += entry_html
            for platform in self.platforms:
                output_html[platform] += "</div>\n\n"
            sidebar_html += f'<p><a href="#{theme}"  target="_self">{theme.replace("-"," ")}</a></p>'

        # generate html file
        html_strings = head_string.split("|")
        for i, string in enumerate(html_strings):
            if string == "STYLE":
                html_strings[i] = style_string
            elif string == "SIDEBAR":
                html_strings[i] = sidebar_html

        for platform in self.platforms:
            html_strings_platform = html_strings.copy()
            for i, string in enumerate(html_strings_platform):
                if string == "CONTENT":
                    html_strings_platform[i] = output_html[platform]
            output_html_platform = "\n\n".join(html_strings_platform)
            output_file_path = os.path.join(f"_{platform}_html", f"{category}.html")
            with open(output_file_path, "w", encoding="utf-8") as output_file:
                output_file.write(output_html_platform)

        print(f"- Updated {n_entry} entries {n_pdf} pdfs {n_img} images in {category}")
        pass
