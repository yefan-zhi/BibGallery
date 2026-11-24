# BibGallery

A local reference library: `Library/<Category>/<Category>.bib` with PDFs and screenshots, shown as galleries. Use it through a Chrome extension backed by a small local service. JabRef can still open the bibs; the service's version always wins.

```
Library/<Category>/        bib + "<key> <Title>.pdf" + "<key> <Title>.jpg / …2.jpg / …3.jpg"
server/                    local service (Python stdlib + bibtexparser), settings.json
extension/                 Chrome extension (load unpacked)
_html/                     static offline galleries (auto-generated, relative links, mac + win)
yefan.bib, yefan_latex.bib merged exports (auto-generated, copied to the export targets)
_archive/                  old scripts and files that are no longer used
```

Citation key: `Author-Year-Theme[-n]`. The `theme` and `zuozhe` fields are derived from the key on every load, so JabRef can show them.

## Setup (once per machine)

1. **Service autostart**
   - mac: `server/install_autostart_mac.sh` (log: `~/Library/Logs/bibgallery.log`)
   - win: `powershell -ExecutionPolicy Bypass -File server\install_autostart_win.ps1`
   - Run it by hand instead: `server/start_mac.command` / `server\start_win.bat`
   - Python: conda env `bibgallery` (needs only `bibtexparser` 2.x).
2. **Extension**: open `chrome://extensions`, turn on Developer mode, click "Load unpacked" and pick `extension/`.
   Then open the extension's details and turn on **Allow access to file URLs**. This is needed for screenshots and imports of `file://` PDFs.
   Shortcut: `Alt+B` opens the popup.
3. Open <http://127.0.0.1:8765>.

## Daily use

| Task | How |
|---|---|
| Save an online PDF | Open the PDF in Chrome → BibGallery popup → **Save this PDF**. The new-entry page reads the DOI or arXiv ID from the PDF, looks up Crossref or arXiv, and suggests `Author-Year-Theme` (adds `-2`, `-3` if taken). It warns about duplicates. Pick a category and theme (or create new ones), then Save. If the lookup fails, paste BibTeX. |
| Link a PDF to an existing entry | On the save page, **Link to an existing entry** suggests entries without a PDF that have the same DOI or a similar title, and you can search all of them. *Link PDF* copies the file in as `<key> <Title>.pdf`. The “already in the library” warning also offers to link (or replace) the PDF. |
| Screenshot a figure | Click a title or image in a gallery. The PDF opens in the BibGallery reader. Press **✂ Snip** (or `Alt+S`) and drag. The region is re-rendered at 200 DPI and saved as `<pdf name>N.jpg`. The gallery updates live. In Chrome's own PDF viewer (a `file://` PDF), use popup → *Capture visible area* → crop. |
| Edit / move / rename | Hover a card, then ✎. Change the category, author, year or theme, and the key, PDF and images are renamed or moved together. Edit any BibTeX field. Reorder or remove images. *Fill missing fields via DOI* adds fields from Crossref. |
| Edit in the reader | **✎ Edit** (`Alt+E`) opens a side panel: category, author, year, theme (the key updates live), the full BibTeX, and *Fill missing via DOI*. If the key or category changes, the reader reloads at the renamed PDF on the same page. |
| Copy BibTeX | ⧉ in a card’s toolbar, or **⧉ BibTeX** in the reader (`Alt+C`). Copies a clean entry for citing, without `file`, `theme`, `zuozhe`, `star` or `complete`. Shift-click copies the LaTeX-encoded version. |
| Star | ☆ on a card (hover) or **☆ Star** in the reader (`Alt+D`). Starred entries are listed in **★ Starred** at the top of the category page and come first in their theme. They are stored as `star = {true}` in the bib. New entries are starred automatically: those saved through BibGallery, plus new keys that appear in a bib from outside, such as JabRef. |
| Star a theme | Click ☆ before a theme heading. Starred themes move to the top of the category page, just below **★ Starred** entries, and get ★ in the sidebar. They are kept in `Library/.starred-themes.json`, separately for each category. |
| Incomplete | A card turns red when the entry has no PDF or no image. `@misc` entries (websites, software…) are labelled **MISC** and never count as incomplete. Hover a red card and click ✓ to mark it complete anyway (`complete = {true}` in the bib); ↺ undoes it. |
| Search | Type in the sidebar box; results update as you type. On a category page it searches only that category: cards stay grouped by theme and the theme list and counts in the sidebar follow the search. On the home page it searches every category, grouped by category, with the matching categories listed in the sidebar. × (or Esc) clears it. The category menu has **All categories**, which goes to the home page. |
| Filters | Three sidebar switches, each **Show / Hide / Only**: *Incomplete*, *My work* (an author is you; names under Tools → *My names*, word order doesn’t matter) and *Pending*. Default: show incomplete, show my work, hide pending. Cards, theme boxes, the sidebar theme list, every count, and the home-page tiles and bars follow the filters; anything left empty is hidden. Remembered per browser; works in `_html/` too. |
| Zoom | **− / +** next to the BibGallery title change the row height (cards and images) from 10% to 100% in 10% steps; text size never changes. 50% is the original size; at 10–20% a card shows just its key. The current level is in the buttons' tooltip. Remembered per browser; works in `_html/` too. |
| Venue | Each card shows the venue on one line under the key (cut with … if long). Conferences collapse to their short name — ACADIA, IASS, ICRA, RILEM, SIGGRAPH… — with no year or theme; journals keep their name. Other types say what they are: `@book` → **Book**, `@inbook`/`@incollection` → **In: <book title>**, `@techreport` → **Inria Tech Report**, theses → **ETH Zurich PhD Thesis** / **MIT Master's Thesis** (a long institution name goes after the label). The short-name rules and aliases are in `short_venue()` in `server/bibgallery/util.py`. |
| Pending | Hover a card and click ⏸ to mark it pending (`pending = {true}` in the bib; ▶ undoes it). Pending cards are yellow with a **PENDING** label. Pending and complete are independent. Hidden by default (see Filters). |
| Delete an image | Hover an image and click ×. The image moves to `Library/.trash/` and is removed from the bib. |
| Show in folder | The folder icon (card toolbar, or the round buttons by the key in the PDF reader) opens Finder / Explorer with the PDF selected. |
| Notes | Hover a card and click the note icon to write a note. Notes are stored in the entry’s `biji` field (several notes are separated by a line `---`) and appear as boxes before the images. Click a note to edit it; × deletes it after a confirmation. `biji` is left out of *Copy BibTeX*. |
| Mark up images | Hover an image and click its pencil: draw with the **pen**, the **highlighter**, or click and type **text** (5 colours, 5 sizes, undo with ⌘Z). **Save** overwrites the image; the previous version is copied to `Library/.trash`. In the PDF reader, the “Snip saved” message after a snip has an **Edit image** button that opens the snip in the same editor. |
| Notes in the reader | **✍ Take note** (`Alt+N`) in the PDF reader opens a panel with this paper's notes: write a new one (⌘/Ctrl+Enter saves) or delete one (with confirmation). They are the same `biji` notes shown on the gallery card. |
| Reorder images | Drag an image to a new position within its entry. Only the order of the images in the entry’s BibTeX `file` field changes (files are not renamed); the gallery shows images in that order. |
| Attach files | Drag PDFs or images onto a card, or use ＋. The file is copied into the category folder and renamed. Each key has exactly one PDF: attaching a PDF replaces the current one, which moves to `.trash`. Images named after the old PDF are renamed to match the new one. |
| Delete | 🗑 on a card. The entry and its files go to `Library/.trash/<time>-<key>/`. |
| New entry without a PDF in Chrome | Gallery sidebar or popup → *New entry*. Enter a DOI or arXiv ID, or paste BibTeX. You can add a PDF file. |
| Selected bib for a paper | Tools → choose a `.tex` or `.typ` file. Writes `yefan_selected.bib` and `yefan_latex_selected.bib` and lists keys missing from the library. |
| Export targets | Tools → edit the list (CV, Portfolio, paper folders). Exports run automatically after each change. |
| Library check | Tools → lists entries without a PDF, missing or unlinked files, bad keys and odd characters. *Link files* registers `<key> …` files that are not in the bib. |

## Two machines (Box)

Only one machine writes. Each service claims `Library/.bibgallery.lock` with a heartbeat. The other machine runs read-only and still shows live updates as Box syncs. If the writer machine is off, use Tools → **Take over writer lock** (the lock also expires after 15 minutes without a heartbeat).

## Safety

- Every bib write first copies the old file to `server/state/bib_backups/<Category>/` (keeps 30).
- The service listens on 127.0.0.1 only and rejects write requests from other websites.
- One-shot rebuild without the service: `python server/run.py --once`.
