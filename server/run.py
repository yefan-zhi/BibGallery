"""BibGallery local service.

    python server/run.py            # run the service (http://127.0.0.1:8765)
    python server/run.py --once     # one-shot: reload, static HTML, yefan*.bib, copies (old bib_update.py)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bibgallery import exports, server  # noqa: E402
from bibgallery.library import Store  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.once:
        st = Store()
        st.require_writable()
        exports.write_static(st)
        for m in exports.export_all(st, force=True):
            print(m)
        for c in st.categories_summary():
            print(f"- {c['entries']:4d} entries  {c['name']}")
    else:
        server.serve(a.port)
