"""Transparent background for stills of the `one` viewer (white background, black silhouette lines): white regions that touch the
image border, and enclosed white regions whose rim is mostly a dark silhouette line, become transparent; saturated highlights on a
white object (rim of light pixels) are kept.
    python paper_rss/cut_background.py in.png out.png [in2.png out2.png ...]
"""
import sys, numpy as np
from PIL import Image
from scipy import ndimage

for src, dst in zip(sys.argv[1::2], sys.argv[2::2]):
    a = np.asarray(Image.open(src).convert('RGB')); white = (a == 255).all(-1); lum = a.mean(-1)
    lab, n = ndimage.label(white); bg = np.zeros(n + 1, bool)
    bg[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True; bg[0] = False
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if bg[i]:
            continue
        sl = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in sl); m = lab[sl] == i
        rim = ndimage.binary_dilation(m, iterations=3) & ~m
        bg[i] = rim.any() and (lum[sl][rim] < 90).mean() > 0.5
    alpha = np.where(bg[lab], 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([a, alpha]), 'RGBA').save(dst)
    print(f'{dst}: transparent share {float((alpha == 0).mean()):.3f}, enclosed regions cut {int(bg.sum()) - len(set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0})}')
