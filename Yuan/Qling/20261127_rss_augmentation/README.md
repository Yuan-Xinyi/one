# RSS 2027 extended abstract: demonstration augmentation at extreme scale and location

Document folder in the layout of the lab's `doc-maker` skill (https://github.com/wanweiwei07/skills, cloned to `/home/lqin/ext/wan_skills`):

    scripts/   programs that produce every figure (re-run to regenerate), the numbers, the checks
    imgs/      the figures: overview_half.png, method_full.png, results_half.png (+ the render used in the overview)
    tex/       main.tex, refs.bib, IEEEtran.cls of the official RSS template, main.pdf
    slides/    empty so far
    videos/    empty so far

House style followed here: figures are made at the exact size of a HALF or FULL slide with `figstyle` (every text item 18 pt in one
typeface, every line 1.5 pt, text typeset by LaTeX); a HALF figure takes one column of the paper and the FULL figure both columns
(`\halffig`, `\fullfig`), so the figure text prints at about 10 pt; no paragraph, caption or note ends with a line less than one
third full (fixed by rewording only); renders are made off screen with `one_capture.OffscreenCapture`.
The venue template decides the rest: IEEEtran of RSS with pdfLaTeX (not the two-column article of the skill), no `microtype`,
at most 5 pages of content and 1 page of references, anonymous, no external links, no acknowledgments.

Build: `cd tex && latexmk -pdf main.tex`. The content ends on page 5 (the reference list starts in its last lines).

Figures and checks (run inside `scripts/`; nothing here runs an experiment, everything reads the stored results under `../../augment/runs`):

    python paper_numbers.py                      # pooled numbers of the three test batches -> numbers.json
    python figdata.py                            # example requests and table data of the illustrative figures -> ../imgs/fig_data.npz
    env -u DISPLAY LD_LIBRARY_PATH=<one env>/lib <one env>/bin/python render_overview.py     # -> ../imgs/render_overview.png
    python make_figs.py                          # -> ../imgs/overview_half.png, method_full.png, results_half.png
    python check_last_lines.py ../tex/main.pdf 1 5      # short last lines (table rows and the lines before display formulas are false hits)
    bash sync_to_paper_repo.sh                   # copy into the paper repository synced with Overleaf (pull first, commit and push after)

Local deviations from the skill, with the reason:
- `check_last_lines.py` repeats the test of the skill's `check_lines.py` with poppler, because PyMuPDF is not installed here.
- `render_overview.py` creates the World without `visible=False` (the local `one` has no such argument; the run is headless, no window)
  and sets the camera's near / far fields at run time (the setters of the local `one` raise a TypeError).
- The preamble keeps the review-note macros of the Overleaf version; `CJKutf8` is loaded only with `\shownotestrue`, because with that
  package a local pdfLaTeX build selects no bold, italic or small-caps font.

`tex/refs.bib`: 19 entries, each checked against the arXiv listing, the Crossref record or the proceedings page on 2026-11-27.
`tex/old_entries.bib`: the entries of the constraint-composition draft that the present text does not cite (appended in the paper repository).

Where the numbers of the text come from: Table I and Fig. 3 from `augment/runs/{e1,e1b,e1c}` (`stats_v3.json`, `e1/summary.json`,
`e1b/e4.json`); Table II from `augment/runs/{e1b5,e1b30,e1rot,e2,frames}` and `fr3/augment/runs`; throughput from `augment/runs/e3`;
path quality from `augment/runs/e1b/quality_v3.json`. Result report: `reports/augment_overnight_1127_zh.md`; literature check:
`reports/augment_literature_1127_zh.md`.

Not in the paper because they do not exist yet: the learning experiment (H3), external generators run on the same requests, real-robot runs.
