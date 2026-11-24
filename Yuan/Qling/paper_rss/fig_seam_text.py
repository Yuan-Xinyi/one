"""Text of the saddle-seam and brush-line schematics as separate pieces in the standard LaTeX look (Computer Modern, black):
one tight PNG per piece (1200 dpi, transparent background), named after what it shows, to be placed and scaled by hand on the clean figures.
    python paper_rss/fig_seam_text.py <dir> [font size in pt, default 16]
The PNG carries its resolution, so that a program that honours it (PowerPoint, Keynote: Insert > Picture) places the text at this font size.
"""
import os, subprocess, sys, tempfile
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else 'reports/fig_seam/text'; os.makedirs(OUT, exist_ok=True)
PT = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0
DPI = 1200
PRE = (r'\RequirePackage{fix-cm}' '\n' r'\documentclass[border=1pt]{standalone}' '\n'
       rf'\DeclareMathSizes{{{PT}}}{{{PT}}}{{{0.7 * PT:.2f}}}{{{0.5 * PT:.2f}}}' '\n' r'\begin{document}' '\n' rf'\fontsize{{{PT}}}{{{1.2 * PT:.1f}}}\selectfont ')
SETS = {1: (1, 'm', 'R_m', 'R_m'), 2: (1, 'b', 'R_b', 'R_b'), 3: (2, 'm', r'R_m{+}\delta', 'R_m+delta'), 4: (2, 'b', r'R_b{+}\delta', 'R_b+delta')}
RES = {1: ('R_m', 'R_m'), 2: ('R_b', 'R_b'), 3: (r'R_m-\delta', 'R_m - delta'), 4: (r'R_b-\delta', 'R_b - delta')}
SUB = {1: 'torch tip on the main pipe', 2: 'torch tip on the branch pipe', 3: r'second torch point at the height $\delta$ above the main pipe',
       4: r'second torch point at the distance $\delta$ from the branch pipe'}
plain = lambda t: t.replace(r'$\delta$', 'delta')
items = []                                                  # (file name without .png, LaTeX)
for k in (1, 2, 3, 4):
    pt, ax, R, Rn = SETS[k]; res, resn = RES[k]
    items += [(f'row {k}', f'row {k}'),
              (f'p_{pt} in C(a_{ax}, {Rn})', rf'$p_{pt}\in\mathcal{{C}}(a_{ax},\,{R})$'),
              (plain(SUB[k]), SUB[k]),
              (f'n_{k}^T J_p_{pt}', rf'$n_{k}^{{\top}}J_{{p_{pt}}}$'),
              (f'd_{k} - {resn}', rf'$d_{k}-{res}$'),
              (f'row of A n_{k}^T J_p_{pt}, residual d_{k} - {resn}', rf'row of $A$:\; $n_{k}^{{\top}}J_{{p_{pt}}}$ \qquad residual:\; $d_{k}-{res}$'),
              (f'n_{k}', rf'$n_{k}$'), (f'd_{k}', rf'$d_{k}$')]
items += [(n, f'${n}$') for n in ('p_1', 'p_2', 'a_m', 'a_b', 'R_m', 'R_b', 'L', 'a', 'c', 'e_1', 'e_2')]
items += [('delta', r'$\delta$'), ('abs(p_1p_2) = L', r'$|p_1p_2|=L$'),
          # the composed constraint
          ('The composed constraint, four rows together', r'\textbf{The composed constraint: four rows together}'),
          ('neither the seam nor the torch direction is written; both follow from the rows', 'neither the seam nor the torch direction is written; both follow from the rows'),
          ('saddle seam = rows 1 cap 2 (path of p_1)', r'saddle seam $=$ rows 1 $\cap$ 2 \; (path of $p_1$)'),
          ('path of p_2 = rows 3 cap 4 (offset delta)', r'path of $p_2$ $=$ rows 3 $\cap$ 4 \; (offset $\delta$)'),
          ('torch direction p_1 to p_2, all four rows and abs(p_1p_2) = L', r'torch direction $p_1\!\to p_2$:\; all four rows and $|p_1p_2|=L$'),
          ('row of A', 'row of $A$:'), ('residual', 'residual:'), ('path of p_2', 'path of $p_2$'),
          # the training constraint brush-line
          ('p_1, p_2 in L(c, a)', r'$p_1,\,p_2\in\mathcal{L}(c,\,a)$'), ('p_1 in L(c, a)', r'$p_1\in\mathcal{L}(c,\,a)$'), ('p_2 in L(c, a)', r'$p_2\in\mathcal{L}(c,\,a)$'),
          ('training constraint, both ends of the brush edge on one straight line', 'training constraint: both ends of the brush edge on one straight line'),
          ('rows of A e_1^T J_p_i, e_2^T J_p_i with e_1, e_2 perp a, i = 1,2 (4 rows)',
           r'rows of $A$:\; $e_1^{\top}J_{p_i},\ e_2^{\top}J_{p_i}$ \; with $e_1,e_2\perp a$,\; $i=1,2$ \; (4 rows)'),
          ('e_1^T J_p_1, e_2^T J_p_1', r'$e_1^{\top}J_{p_1},\ e_2^{\top}J_{p_1}$'), ('e_1^T J_p_2, e_2^T J_p_2', r'$e_1^{\top}J_{p_2},\ e_2^{\top}J_{p_2}$'),
          ('e_j^T (p_1 - c), j = 1,2', r'$e_j^{\top}(p_1-c),\ j=1,2$'), ('e_j^T (p_2 - c), j = 1,2', r'$e_j^{\top}(p_2-c),\ j=1,2$'),
          ('left to the brush, sliding along the line and rolling about it', 'left to the brush: sliding along the line and rolling about it'),
          ('trained on', 'trained on'), ('runs without retraining on', 'runs without retraining on'), ('4 rows', '4 rows'), ('3 free directions', '3 free directions')]
# names of the task, of its parts and of the constraints
items += [(n, n) for n in ('saddle weld', 'saddle seam', 'branch joint', 'main pipe', 'branch pipe', 'torch', 'seam contact', 'torch angle')]
items += [(n, n.replace('-', '--')) for n in ('brush-line', 'pen-cylinder', 'tip-main', 'tip-branch', 'shaft-main', 'shaft-branch', 'torch-seam')]

assert len({n for n, _ in items}) == len(items), 'file names must be distinct'
build = tempfile.mkdtemp(prefix='seam_text_')
for i, (name, body) in enumerate(items):
    open(f'{build}/t{i}.tex', 'w').write(PRE + body + '\n' r'\end{document}' '\n')
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', f't{i}.tex'], cwd=build, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:]); raise SystemExit(f'LaTeX failed on {name}')
    subprocess.run(['pdftocairo', '-png', '-transp', '-r', str(DPI), '-singlefile', f'{build}/t{i}.pdf', f'{build}/t{i}'], check=True)
    Image.open(f'{build}/t{i}.png').save(f'{OUT}/{name}.png', dpi=(DPI, DPI))          # the resolution is written into the file
print(f'{len(items)} pieces at {PT:g} pt, {DPI} dpi -> {OUT}')
