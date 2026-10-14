"""Markdown (with $...$ / $$...$$ math and tables) -> PDF through headless Chrome and KaTeX.
    python compose/md2pdf.py in.md out.pdf
"""
import re, sys, subprocess, tempfile, os, markdown
src, out = sys.argv[1], sys.argv[2]
text = open(src, encoding='utf-8').read()
# protect math from the markdown converter
blocks = []
def keep(m):
    blocks.append(m.group(0)); return f'@@MATH{len(blocks) - 1}@@'
text = re.sub(r'\$\$.*?\$\$', keep, text, flags=re.S)
text = re.sub(r'(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)', keep, text)
html = markdown.markdown(text, extensions=['tables', 'fenced_code', 'sane_lists'])
for i, b in enumerate(blocks):
    html = html.replace(f'@@MATH{i}@@', b.replace('\\', '\\\\') if False else b)
base = 'file://' + os.path.dirname(os.path.abspath(src)) + '/'
page = f'''<!doctype html><html><head><meta charset="utf-8"><base href="{base}">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
body {{ font-family: "Noto Serif CJK SC", "Noto Serif CJK TC", "Noto Sans CJK SC", serif; font-size: 10.5pt; line-height: 1.6; max-width: 17cm; margin: 0 auto; color: #111; }}
h1 {{ font-size: 18pt; margin-top: 0; }} h2 {{ font-size: 13.5pt; margin-top: 1.4em; border-bottom: 1px solid #999; padding-bottom: 2px; }} h3 {{ font-size: 11.5pt; }}
table {{ border-collapse: collapse; font-size: 9pt; margin: 0.6em 0; }} tr {{ page-break-inside: avoid; }} h1, h2, h3 {{ page-break-after: avoid; }} th, td {{ border: 1px solid #888; padding: 3px 6px; vertical-align: top; }} th {{ background: #eee; }}
blockquote {{ border-left: 3px solid #999; margin: 0.6em 0; padding: 0.2em 0.8em; color: #333; }}
code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 9pt; }} .katex-display {{ margin: 0.5em 0; }}
.fig {{ margin: 0.9em 0 1.1em 0; page-break-inside: avoid; text-align: center; }} .fig img {{ max-width: 100%; }}
.fig .cap {{ font-size: 9pt; color: #333; text-align: left; margin: 0.35em 0.5em 0 0.5em; line-height: 1.5; }}
.fig.half img {{ max-width: 48%; }}
@page {{ size: A4; margin: 18mm 16mm; }}
</style></head><body>{html}
<script>document.addEventListener("DOMContentLoaded", function() {{ renderMathInElement(document.body, {{delimiters: [{{left: "$$", right: "$$", display: true}}, {{left: "$", right: "$", display: false}}], throwOnError: false}}); }});</script>
</body></html>'''
tmp = tempfile.NamedTemporaryFile('w', suffix='.html', delete=False, encoding='utf-8'); tmp.write(page); tmp.close()
subprocess.run(['google-chrome', '--headless=new', '--disable-gpu', '--no-sandbox', '--run-all-compositor-stages-before-draw', '--virtual-time-budget=8000',
                '--no-pdf-header-footer', f'--print-to-pdf={os.path.abspath(out)}', 'file://' + tmp.name], check=True, capture_output=True)
print('wrote', out, os.path.getsize(out), 'bytes')
