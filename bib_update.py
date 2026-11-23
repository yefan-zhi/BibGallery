"""One-shot rebuild (same as `python server/run.py --once`).
Normally not needed: the BibGallery service updates everything live."""
import os
import runpy
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.argv = [os.path.join(here, "server", "run.py"), "--once"]
runpy.run_path(sys.argv[0], run_name="__main__")
