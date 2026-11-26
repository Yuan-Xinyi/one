"""The three arm stills of augment/example_render.py side by side with captions -> reports/figs/example_arm.png."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reports', 'figs'); INK, INK2, SURF = '#1f1f1d', '#6b6b66', '#fcfcfb'
CAPS = [(0, '示范：7 cm 的 S 形', '机械臂几乎不用动'), (4, '放大 8 倍，偏左（56 cm）', '起笔姿态和示范时不同；画的过程中整条手臂都在移动'), (5, '放大 8 倍，旋转 90°', '同一个图案换个朝向，手臂的摆法又不一样')]

if __name__ == '__main__':
    for cand in ('Noto Sans CJK SC', 'Noto Sans CJK JP'):
        if any(x.name == cand for x in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = cand; break
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.75), facecolor=SURF)
    for ax, (k, t, sub) in zip(axes, CAPS):
        im = plt.imread(f'{FIG}/example_arm_{k}.png'); h, w = im.shape[:2]; ax.imshow(im[int(0.03 * h):int(0.90 * h), int(0.04 * w):int(0.96 * w)]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(t, loc='left', fontsize=13, color=INK, fontweight='bold', pad=24); ax.text(0.0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2, va='bottom')
    fig.suptitle('同一条示范，机械臂画原图和画 8 倍图时的姿态（实心：起笔时；半透明：画到一半和画完时）', x=0.01, y=0.985, ha='left', fontsize=14, color=INK, fontweight='bold')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.01, wspace=0.03); fig.savefig(f'{FIG}/example_arm.png', dpi=130, facecolor=SURF)
