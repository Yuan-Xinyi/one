#!/bin/bash
# Copy the generated figures and the table body into the paper repository (synchronised with Overleaf through GitHub).
# The text (main.tex, refs.bib) lives only in the paper repository; the copies in this folder are frozen at draft v3.
# Usage (from Yuan/Qling): python3 paper_rss/make_figs.py && python3 paper_rss/make_tables.py && bash paper_rss/sync_paper_repo.sh
set -e
PAPER=${PAPER:-/home/lqin/rss2027-constraint-composition}
HERE=$(dirname "$(readlink -f "$0")")
git -C "$PAPER" pull --ff-only
cp "$HERE"/figs/fig_*.pdf "$PAPER"/figs/
cp "$HERE"/tab_single.tex "$PAPER"/
git -C "$PAPER" status --short
