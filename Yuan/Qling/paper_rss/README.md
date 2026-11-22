# RSS 2027 extended abstract: figure and table sources

The paper itself is in a separate repository, `/home/lqin/rss2027-constraint-composition` (GitHub `Yuan-Xinyi/rss2027-constraint-composition`, private, linked to Overleaf). It uses the official RSS template.

- `make_figs.py`: writes `figs/fig_{grammar,inv,transfer,case}.pdf` (TrueType fonts, as RSS requires).
- `make_tables.py`: writes `tab_single.tex` and prints every number quoted in the text.
- `sync_paper_repo.sh`: copies the figures and the table body into the paper repository; commit and push there.
- `main.tex`, `refs.bib`, `rss2027_composition_draft.pdf`: draft v3 in the placeholder layout, frozen. Edit the text only in the paper repository or on Overleaf.
