"""Compatibility shim. The implementation now lives in server/bibgallery/."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "server"))

from bibgallery.util import BibUtils, QuickUtils  # noqa: E402,F401
