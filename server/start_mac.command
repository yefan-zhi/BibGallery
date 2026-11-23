#!/bin/bash
# Double-click to run the BibGallery service in a Terminal window.
cd "$(dirname "$0")/.."
exec "$HOME/miniconda3/envs/bibgallery/bin/python" server/run.py
