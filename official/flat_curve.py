"""Overview of three equal-budget training paths. Always read the audited tables."""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator, FuncFormatter
import numpy as np

from flat_progress import COLUMNS, rows

COLORS = {'uniform': '#385883', 'plain': '#08776d', 'tree': '#ba531b'}
MARKERS = {'uniform': '^', 'plain': 'o', 'tree': 's'}
LABELS = {'uniform': '均匀 PPO', 'plain': '更新风险，不分裂', 'tree': '更新风险，加分裂'}


def prepare(data, early):
    x = np.asarray(list(data))
    assert 59 <= x[-1] <= 65 and np.array_equal(x, np.arange(54, x[-1] + 1))
    series = {}
    for m in COLUMNS:
        y = np.array([data[t][m]['clean'] for t in x])
        assert y.dtype.kind in 'iu' and y[0] == 100823 and np.all((0 <= y) & (y <= 102400))
        single = early[m]['clean']
        assert type(single) is int and 0 <= single <= 102400
        series[m] = y.astype(np.int64), single
    return x, series


def draw(data, early, dest, preview=False):
    x, series = prepare(data, early)
    end = int(x[-1])
    mpl.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
    ink, tone, paper = '#132f42', '#49627a', '#ffffff'
    fig = plt.figure(figsize=(13.6, 9.25), facecolor=paper)
    def txt(x, y, s, size=11, color=ink, bold=False, align='left'):
        return fig.text(x, y, s, ha=align, va='center', fontsize=size, color=color,
                        weight='bold' if bold else 'normal')
    title = '等步数下，重采样与均匀 PPO 的成功率'
    txt(.053, .951, ('示例数据 · ' if preview else '') + title, 21, bold=True)
    txt(.947, .949, f'图例为第 {end},000 轮成绩', 12, tone, True, 'right')
    txt(.054, .898, '五项任务等权 · 每点 102,400 局 · 实线在第 58,000 轮后接延长训练的结果', 11.5, tone)
    for m, l in zip(COLUMNS, (.055, .312, .636), strict=True):
        color = COLORS[m]
        fig.add_artist(Line2D([l, l + .036], [.84, .84], lw=2.25, color=color, transform=fig.transFigure))
        fig.add_artist(Line2D([l + .018], [.84], marker=MARKERS[m], ms=6.6, color=color, transform=fig.transFigure))
        txt(l + .046, .84, LABELS[m] + f"    {series[m][0][-1]/1024:.3f}%", 11.5, color, True)
    up = fig.add_axes([.112, .477, .83, .309])
    low = fig.add_axes([.112, .165, .83, .181])
    for ax in (up, low):
        ax.set_xlim(53.62, end + .55)
        ax.set_xticks(x, labels=[f'{t},000' for t in x])
        ax.tick_params(axis='both', length=0, labelsize=10, colors=tone, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis='y', color='#dae3e9', lw=.75)
        ax.set_axisbelow(True)
        ax.axvline(58.49, color='#74899b', ls=(0, (2, 3)), lw=.9, zorder=0)
        if end == 65:
            ax.axvspan(64.5, 65.55, lw=0, color='#eaf2f7', zorder=0)
    up.yaxis.set_major_formatter(PercentFormatter(100, 1))
    up.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    vals = np.concatenate([np.append(y, v) for y, v in series.values()]) / 1024
    pad = max(.07, float(np.ptp(vals)) * .12)
    up.set_ylim(vals.min() - pad, vals.max() + pad)
    for m in COLUMNS:
        y, old = series[m]
        color = COLORS[m]
        up.plot([58, 59], [y[4] / 1024, old / 1024], color=color, ls=(0, (3, 2)), lw=1.4)
        up.plot([59], [old / 1024], marker='D', ms=7, mec=color, mfc=paper, mew=1.45)
        up.plot(x, y / 1024, lw=2.2, color=color, marker=MARKERS[m], ms=6.6, mec=paper, mew=.8)
    txt(.055, .393, '相对同轮均匀 PPO 多成功的局数', 13.5, bold=True)
    txt(.942, .392, '正数为多成功，负数为少成功', 10.5, tone, align='right')
    low.axhline(0, color='#74899b', lw=1)
    delta = np.stack([(series[m][0] - series['uniform'][0])[1:] for m in COLUMNS[1:]])
    radius = max(60, float(np.ptp(delta)), float(np.max(abs(delta))))
    low.set_ylim(min(0, delta.min()) - radius * .24, max(0, delta.max()) + radius * .24)
    low.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    def signed(v):
        return '0' if not v else f'{int(v):+d}'.replace('-', '−')
    low.yaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v)))
    for idx, m in enumerate(COLUMNS[1:]):
        color = COLORS[m]
        xs = x[1:] + (idx - .5) * .43
        low.bar(xs, delta[idx], width=.315, color=color, alpha=.93)
        for pos, v in zip(xs, delta[idx], strict=True):
            low.annotate(signed(v), (pos, v), ha='center', va='bottom' if v >= 0 else 'top',
                         xytext=(0, 3 if v >= 0 else -3), textcoords='offset points', fontsize=8.3, color=color,
                         bbox=dict(boxstyle='square,pad=.04', fc=paper, ec='none', alpha=.87))
    tail = '蓝色底纹为延长版关熵后的结果。' if end == 65 else '延长版将在第 64,000 轮后关熵。'
    txt(.055, .082, '竖线分隔重启前后的检查点。虚线和空心菱形为原训练在第 59,000 轮的关熵终点，不计入下图。' + tail, 10.3, tone)
    txt(.055, .047, '每组仅训练一次。两种重采样都在全库按首帧风险抽样，分裂组还在全任务中选择途中状态。区间和各任务差异见表。', 10.3, tone)
    fig.savefig(dest, dpi=140, facecolor=paper)
    plt.close(fig)


if __name__ == '__main__':
    assert len(sys.argv) == 3
    table, data, early = rows(Path(__file__).parent, int(sys.argv[1]))
    draw(data, early, Path(sys.argv[2]))
