"""Text of the saddle-seam schematics as separate LaTeX-compiled pieces (one tight PDF and one transparent PNG per piece),
to be placed and scaled by hand on the clean figures of fig_seam_schematic.py.  Times (newtx), the colours of the figures.
    python paper_rss/fig_seam_text.py <dir>
Writes <dir>/<name>.pdf, <dir>/<name>.png (600 dpi), <dir>/tex/<name>.tex and <dir>/index.png (all pieces with their file names).
"""
import os, subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1] if len(sys.argv) > 1 else 'reports/fig_seam/text'; os.makedirs(OUT + '/tex', exist_ok=True)
COL = dict(r1='c8374f', r2='e0a021', r3='157f8c', r4='6a62b4', seam='e8641b', ink='1c1c1c', grey='333333', line='2a62b8')
PRE = (r'\documentclass[border=1pt]{standalone}' '\n' r'\usepackage{newtxtext,newtxmath}' '\n' r'\usepackage{xcolor}' '\n' r'\usepackage{tikz}' '\n'
       + ''.join(rf'\definecolor{{{k}}}{{HTML}}{{{v.upper()}}}' '\n' for k, v in COL.items()) + r'\begin{document}' '\n')
SETS = {1: (1, 'm', 'R_m'), 2: (1, 'b', 'R_b'), 3: (2, 'm', r'R_m{+}\delta'), 4: (2, 'b', r'R_b{+}\delta')}
RES = {1: 'R_m', 2: 'R_b', 3: r'R_m-\delta', 4: r'R_b-\delta'}
SUB = {1: 'torch tip on the main pipe', 2: 'torch tip on the branch pipe', 3: r'second torch point at the height $\delta$ above the main pipe',
       4: r'second torch point at the distance $\delta$ from the branch pipe'}
items = []                                                  # (file name, colour, LaTeX)
for k in (1, 2, 3, 4):
    pt, ax, R = SETS[k]
    items += [(f'row{k}_chip', None, rf'\tikz[baseline=(n.base)]\node[fill=r{k},rounded corners=2pt,inner sep=3pt,text=white,font=\bfseries](n){{row {k}}};'),
              (f'row{k}_set', f'r{k}', rf'$p_{pt}\in\mathcal{{C}}(a_{ax},\,{R})$'),
              (f'row{k}_caption', 'grey', SUB[k]),
              (f'row{k}_row_of_A', f'r{k}', rf'$n_{k}^{{\top}}J_{{p_{pt}}}$'),
              (f'row{k}_residual', f'r{k}', rf'$d_{k}-{RES[k]}$'),
              (f'row{k}_line', f'r{k}', rf'row of $A$:\; $n_{k}^{{\top}}J_{{p_{pt}}}$ \qquad residual:\; $d_{k}-{RES[k]}$'),
              (f'label_n{k}', f'r{k}', rf'$n_{k}$'), (f'label_d{k}', f'r{k}', rf'$d_{k}$')]
items += [('label_p1', 'ink', '$p_1$'), ('label_p2', 'ink', '$p_2$'), ('label_a_m', 'grey', '$a_m$'), ('label_a_b', 'grey', '$a_b$'),
          ('label_R_m', 'ink', '$R_m$'), ('label_R_b', 'ink', '$R_b$'), ('label_delta', 'ink', r'$\delta$'), ('label_L', 'ink', '$L$'),
          ('label_p1p2_L', 'ink', r'$|p_1p_2|=L$'),
          ('total_title', 'ink', r'\textbf{The composed constraint: four rows together}'),
          ('total_caption', 'grey', 'neither the seam nor the torch direction is written; both follow from the rows'),
          ('total_seam', 'seam', r'saddle seam $=$ rows 1 $\cap$ 2 \; (path of $p_1$)'),
          ('total_path_p2', 'r3', r'path of $p_2$ $=$ rows 3 $\cap$ 4 \; (offset $\delta$)'),
          ('total_direction', 'ink', r'torch direction $p_1\!\to p_2$:\; all four rows and $|p_1p_2|=L$'),
          ('word_row_of_A', 'ink', 'row of $A$:'), ('word_residual', 'ink', 'residual:'),
          ('word_saddle_seam', 'seam', 'saddle seam'), ('word_path_of_p2', 'r3', 'path of $p_2$')]

# the training constraint brush-line (fig_brush_schematic.py)
items += [('brush_chip', None, r'\tikz[baseline=(n.base)]\node[fill=line,rounded corners=2pt,inner sep=3pt,text=white,font=\bfseries](n){brush--line};'),
          ('brush_set', 'line', r'$p_1,\,p_2\in\mathcal{L}(c,\,a)$'), ('brush_set_p1', 'line', r'$p_1\in\mathcal{L}(c,\,a)$'), ('brush_set_p2', 'line', r'$p_2\in\mathcal{L}(c,\,a)$'),
          ('brush_caption', 'grey', 'training constraint: both ends of the brush edge on one straight line'),
          ('brush_rows', 'line', r'rows of $A$:\; $e_1^{\top}J_{p_i},\ e_2^{\top}J_{p_i}$ \; with $e_1,e_2\perp a$,\; $i=1,2$ \; (4 rows)'),
          ('brush_rows_p1', 'line', r'$e_1^{\top}J_{p_1},\ e_2^{\top}J_{p_1}$'), ('brush_rows_p2', 'line', r'$e_1^{\top}J_{p_2},\ e_2^{\top}J_{p_2}$'),
          ('brush_residual_p1', 'line', r'$e_j^{\top}(p_1-c),\ j=1,2$'), ('brush_residual_p2', 'line', r'$e_j^{\top}(p_2-c),\ j=1,2$'),
          ('brush_free', 'ink', 'left to the brush: sliding along the line and rolling about it'),
          ('label_a', 'line', '$a$'), ('label_c', 'line', '$c$'), ('label_e1', 'line', '$e_1$'), ('label_e2', 'line', '$e_2$'),
          ('word_trained_on', 'ink', 'trained on'), ('word_runs_on', 'ink', 'runs without retraining on'), ('word_4_rows', 'ink', '4 rows'), ('word_3_free', 'ink', '3 free directions')]
build = tempfile.mkdtemp(prefix='seam_text_')
for name, col, body in items:
    tex = PRE + (rf'\textcolor{{{col}}}{{{body}}}' if col else body) + '\n' r'\end{document}' '\n'
    open(f'{OUT}/tex/{name}.tex', 'w').write(tex); open(f'{build}/{name}.tex', 'w').write(tex)
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', f'{name}.tex'], cwd=build, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:]); raise SystemExit(f'LaTeX failed on {name}')
    subprocess.run(['cp', f'{build}/{name}.pdf', f'{OUT}/{name}.pdf'], check=True)
    subprocess.run(['pdftocairo', '-png', '-transp', '-r', '600', '-singlefile', f'{OUT}/{name}.pdf', f'{OUT}/{name}'], check=True)
print(f'{len(items)} pieces -> {OUT}')

# index sheet: every piece on white with its file name
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 26)
tiles = [(n, Image.open(f'{OUT}/{n}.png').convert('RGBA')) for n, _, _ in items]
tiles = [(n, im.resize((max(1, im.width // 3), max(1, im.height // 3)))) for n, im in tiles]
colw = 1500; rows = (len(tiles) + 1) // 2; rowh = 96
sheet = Image.new('RGB', (2 * colw, rows * rowh + 20), 'white'); d = ImageDraw.Draw(sheet)
for i, (n, im) in enumerate(tiles):
    x, y = (i // rows) * colw + 20, (i % rows) * rowh + 14
    d.text((x, y + 22), n, fill=(120, 120, 120), font=font); sheet.paste(im, (x + 380, y + (rowh - 28 - im.height) // 2 + 8), im)
sheet.save(f'{OUT}/index.png'); print('index.png')
