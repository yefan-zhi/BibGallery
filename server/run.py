"""BibGallery local service (replaces the old bib_update.py).

    python server/run.py            # run the service (http://127.0.0.1:8765)
    python server/run.py --once     # one-shot: reload, static HTML, yefan*.bib, copies (old bib_update.py)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bibgallery import exports, server  # noqa: E402
from bibgallery.library import Store  # noqa: E402


def allow_cloud_downloads():
    """macOS: let this process trigger downloads of online-only (dataless) Box files.
    Processes started by launchd default to 'off' and get EDEADLK instead."""
    if sys.platform != "darwin":
        return
    try:
        import ctypes
        libc = ctypes.CDLL("libc.dylib", use_errno=True)
        # IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES=3, IOPOL_SCOPE_PROCESS=0, ..._ON=2
        libc.setiopolicy_np(3, 0, 2)
    except Exception as e:  # noqa: BLE001
        print("! could not enable on-demand Box downloads:", e)


if __name__ == "__main__":
    allow_cloud_downloads()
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
