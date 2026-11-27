#!/bin/bash
# Copy the paper into the paper repository (the one synced with Overleaf): main.tex with the figure folder and the reference file
# renamed to that repository's layout, the reference file (the checked entries, then the uncited entries of the earlier draft),
# the three figures.  Usage (pull the repository first, commit and push afterwards):
#     bash scripts/sync_to_paper_repo.sh [repo]
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"; REPO="${1:-/home/lqin/rss2027-constraint-composition}"
sed -e 's#\\graphicspath{{\.\./imgs/}}#\\graphicspath{{imgs/}}#' -e 's#\\bibliography{refs}#\\bibliography{references}#' "$HERE/tex/main.tex" > "$REPO/main.tex"
cat "$HERE/tex/refs.bib" > "$REPO/references.bib"; printf '\n' >> "$REPO/references.bib"; cat "$HERE/tex/old_entries.bib" >> "$REPO/references.bib"
cp "$HERE/imgs/overview_half.png" "$HERE/imgs/method_full.png" "$HERE/imgs/results_half.png" "$REPO/imgs/"
echo "synced to $REPO"
