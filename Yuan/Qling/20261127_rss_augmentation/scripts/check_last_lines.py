"""Short last lines of paragraphs in the paper PDF (house rule of the lab's doc-maker skill: the last line of a paragraph must be
at least one third full; fix by rewording, never by font size, margins or \\vspace).
Same test as doc-maker/scripts/check_lines.py (a row less than MIN full that follows a row more than 90 % full, in the same text
block), but read with poppler's `pdftotext -bbox-layout`, because PyMuPDF is not installed on this machine.
    python check_last_lines.py ../tex/main.pdf [first_page last_page]
Exit code 1 if anything was found.
"""
import re, subprocess, sys

MIN = 1 / 3


def blocks(pdf, f=None, l=None):
    cmd = ['pdftotext', '-bbox-layout'] + (['-f', str(f), '-l', str(l)] if f else []) + [pdf, '-']; x = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout; page = (f or 1) - 1; out = []
    for part in re.split(r'(<page [^>]*>|<block [^>]*>)', x):
        if part.startswith('<page'):
            page += 1
        elif part.startswith('<block'):
            cur = []; out.append((page, cur))
        elif '<line' in part:
            for m in re.finditer(r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</line>', part, re.S):
                cur.append([float(m.group(1)), float(m.group(3)), float(m.group(4)), ' '.join(re.findall(r'<word [^>]*>(.*?)</word>', m.group(5))), float(m.group(4)) - float(m.group(2))])
    return out


def check(pdf, f=None, l=None):
    hits = []
    for page, rows in blocks(pdf, f, l):
        if len(rows) < 2:
            continue
        left = min(r[0] for r in rows); width = max(r[1] for r in rows) - left
        if width <= 0:
            continue
        for prev, cur in zip(rows, rows[1:]):
            if cur[2] - prev[2] > prev[4] * 1.8:
                continue
            if (prev[1] - left) / width > 0.9 and (cur[1] - cur[0]) / width < MIN:
                hits.append((page, (cur[1] - cur[0]) / width, cur[3], prev[3]))
    return hits


if __name__ == '__main__':
    a = sys.argv[1:]; hits = check(a[0], *(int(v) for v in a[1:3]))
    for page, frac, text, prev in hits:
        print(f"page {page}: last line {frac:4.0%} full: '{text}'   (after: '...{prev[-40:]}')")
    print(f'{len(hits)} short line(s) found' if hits else 'no short lines'); sys.exit(1 if hits else 0)
