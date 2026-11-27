# RSS 2027 extended abstract: demonstration augmentation at extreme scale and location

Draft of 2026-11-27, rewritten around the augmentation line (replaces the constraint-composition story of the earlier draft).
Stage 1 limits: 6 pages, at most 5 pages of content and 1 page of references; anonymous; no page numbers, no external links.
The content ends on page 5 (the reference list starts in its last lines), page 6 holds references only.

- `main.tex`: the paper. The preamble is the one of the Overleaf version in the paper repository, with one change: `CJKutf8` and the
  Chinese note macros are left out, because with that package loaded a local pdfLaTeX build selects no bold, italic or small-caps font.
- `references.bib`: 19 entries, each checked against the arXiv listing, the Crossref record or the proceedings page on 2026-11-27.
- `IEEEtran.cls`: the class file of the official RSS template (copied unchanged from the paper repository).
- `figs/`: `fig_overview.pdf`, `fig_method.pdf`, `fig_results.pdf` (TrueType fonts embedded) and the render used in the overview.

Build: `latexmk -pdf main.tex`.

Figures and numbers (run from `Yuan/Qling`; nothing here runs an experiment, everything reads the stored results under `augment/runs`):

    python -m paper_rss_aug.paper_numbers        # pooled numbers of the three test batches -> numbers.json
    python -m paper_rss_aug.figdata              # example requests and table data of the illustrative figures -> figs/fig_data.npz
    env -u DISPLAY PYTHONPATH=. LD_LIBRARY_PATH=<one env>/lib <one env>/bin/python -m paper_rss_aug.render_teaser 2 paper_rss_aug/figs/render_x8_rot.png
    python -m paper_rss_aug.make_figs            # the three figures

Where the numbers of the text come from: Table I and Fig. 3 from `augment/runs/{e1,e1b,e1c}` (statistics files `stats_v3.json`, first-round
summary `e1/summary.json`, ablation records `e1b/e4.json`); Table II from `augment/runs/{e1b5,e1b30,e1rot,e2,frames}` and `fr3/augment/runs`;
throughput from `augment/runs/e3`; path quality from `augment/runs/e1b/quality_v3.json`. The result report is
`reports/augment_overnight_1127_zh.md`, the literature check `reports/augment_literature_1127_zh.md`.

Not in the paper because they do not exist yet: the learning experiment (H3), external generators run on the same requests, real-robot runs.
